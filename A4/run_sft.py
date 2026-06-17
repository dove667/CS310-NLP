import argparse
import copy
import json
import math
import torch
from functools import partial
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM
import tiktoken
from utils import GPTModel, plot_losses


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."

        ### START YOUR CODE ###
        # Format the instruction
        f"\n\n### Instruction:\n{entry['instruction']}"
        ### END YOUR CODE ###
    )

    ### START YOUR CODE ###
    # Format the input
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    ### END YOUR CODE ###

    return instruction_text + input_text


def init_data_loaders(data, tokenizer, batch_size, dataset_class, collate_fn):
    # Split data into train_data, test_data, val_data
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)    # 10% for testing
    val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation

    ### START YOUR CODE ###
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:train_portion + test_portion + val_portion]

    train_loader = DataLoader(
        dataset_class(train_data, tokenizer),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        #drop_last=True,
    )
    test_loader = DataLoader(
        dataset_class(test_data, tokenizer),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        dataset_class(val_data, tokenizer),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    ### END YOUR CODE ###

    return train_loader, test_loader, val_loader


# InstructionDataset class, without masking the instruction_plus_input positions.
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            ### START YOUR CODE ###
            # Format the instruction and input, by calling `format_input()`
            instruction_plus_input = format_input(entry)

            # Format the response
            response_text = f"\n\n### Response:\n{entry['output']}"

            # Concatenate the above two strings
            full_text = instruction_plus_input + response_text

            # Tokenize the full text, and append to self.encoded_texts
            encoded_text = tokenizer.encode(full_text) + [tokenizer.eot_token]
            self.encoded_texts.append(encoded_text)
            ### END YOUR CODE ###

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# InstructionDatasetMask class, with masking the instruction_plus_input positions.
class InstructionDatasetMask(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # New: Separate list for instruction lengths
        self.instruction_lengths = []
        self.encoded_texts = []

        for entry in data:
            ### START YOUR CODE ###
            # Format the instruction and input, by calling `format_input()`
            instruction_plus_input = format_input(entry)

            # Format the response
            response_text = f"\n\n### Response:\n{entry['output']}"

            # Concatenate the above two strings
            full_text = instruction_plus_input + response_text

            # Tokenize the full text, and append to self.encoded_texts
            encoded_text = tokenizer.encode(full_text) + [tokenizer.eot_token]
            self.encoded_texts.append(encoded_text)

            # New: collect instruction lengths, and append to self.instruction_lengths
            instruction_length = len(tokenizer.encode(instruction_plus_input))
            self.instruction_lengths.append(instruction_length)
            ### END YOUR CODE ###

    def __getitem__(self, index):
        # New: return both instruction lengths and texts separately
        return self.instruction_lengths[index], self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
    ):
    batch = [torch.as_tensor(item, dtype=torch.long).flatten() for item in batch]

    # Find the longest sequence in the batch
    batch_max_length = max(len(item)+1 for item in batch)

    # Pad and prepare inputs and targets
    inputs_list, targets_list = [], []

    for item in batch:
        ### START YOUR CODE ###
        # Pad sequence to batch_max_length
        num_padding_tokens = batch_max_length - len(item)
        padding = torch.full((num_padding_tokens,), pad_token_id, dtype=torch.long)
        padded = torch.cat((item, padding), dim=0)

        # Truncate the last token for inputs
        # Shift +1 to the right for targets
        inputs = padded[:-1]
        targets = padded[1:].clone()

        # Keep the real EOS target and mask only padding positions.
        targets[len(item):] = ignore_index
        ### END YOUR CODE ###

        # Optionally truncate to maximum sequence length
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    # Convert list of inputs and targets to tensors and transfer to target device
    ### START YOUR CODE ###
    # Hint: call torch.stack()
    inputs_tensor = torch.stack([inputs for inputs in inputs_list]).to(device)
    targets_tensor = torch.stack([targets for targets in targets_list]).to(device)
    ### END YOUR CODE ###

    return inputs_tensor, targets_tensor


def custom_collcate_fn_mask(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
    ):
    batch = [(length, torch.as_tensor(item, dtype=torch.long).flatten()) for length, item in batch]

    batch_max_length = max(len(item)+1 for _, item in batch)
    # New: get the instruction & input lengths from the batch
    input_lengths = [length for length, _ in batch]

    inputs_list, targets_list = [], []
    for input_length, item in batch:
        num_padding_tokens = batch_max_length - len(item)
        padding = torch.full((num_padding_tokens,), pad_token_id, dtype=torch.long)
        padded = torch.cat((item, padding), dim=0)
        inputs = padded[:-1]
        targets = padded[1:].clone()

        # New: Mask the instruction & input positions in targets with ignore_index
        if input_length > 1:
            targets[:input_length-1] = ignore_index
        
        # Keep the real EOS target and mask only padding positions.
        targets[len(item):] = ignore_index
        
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    inputs_tensor = torch.stack([inputs for inputs in inputs_list]).to(device)
    targets_tensor = torch.stack([targets for targets in targets_list]).to(device)
    ### END YOUR CODE ###

    return inputs_tensor, targets_tensor
    ### END YOUR CODE ###


def evaluate_loss(model, criterion, device, data_loader):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            total_loss += loss.item()
    return total_loss / len(data_loader)


def train_model(model, optimizer, scheduler, criterion, device, n_epochs, train_loader, val_loader, val_interval):
    ### START YOUR CODE ###
    if val_interval <= 0:
        raise ValueError("val_interval must be a positive integer")

    train_losses, val_losses = [], []
    steps_seen, examples_seen = [], []
    global_step = 0
    total_examples_seen = 0
    running_train_loss = 0
    steps_since_eval = 0
    total_training_steps = n_epochs * len(train_loader)
    best_val_loss = float("inf")
    best_state_dict = copy.deepcopy(model.state_dict())
    early_stop_counter = 0
    patience = 3

    for epoch in range(n_epochs):
        model.train()
        stop_training = False
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            logits = model(inputs)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            global_step += 1
            total_examples_seen += inputs.shape[0]
            running_train_loss += loss.item()
            steps_since_eval += 1

            should_eval = global_step % val_interval == 0 or global_step == total_training_steps
            if should_eval:
                train_loss = running_train_loss / steps_since_eval
                val_loss = evaluate_loss(model, criterion, device, val_loader)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                steps_seen.append(global_step)
                examples_seen.append(total_examples_seen)
                print(
                    f"step {global_step}/{total_training_steps} | "
                    f"examples_seen {total_examples_seen} | "
                    f"train_loss {train_loss:.4f} | "
                    f"val_loss {val_loss:.4f}",
                    flush=True,
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state_dict = copy.deepcopy(model.state_dict())
                    early_stop_counter = 0
                else:
                    early_stop_counter += 1
                    if early_stop_counter >= patience:
                        print(
                            f"Early stopping at step {global_step}: "
                            f"val_loss did not improve for {patience} evals.",
                            flush=True,
                        )
                        stop_training = True
                running_train_loss = 0
                steps_since_eval = 0
                model.train()
                if stop_training:
                    break
        if stop_training:
            break

    ### END YOUR CODE ###
    return steps_seen, examples_seen, train_losses, val_losses, best_state_dict

def main(args):
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    allowed_max_length = 1024
    tokenizer = tiktoken.get_encoding("gpt2")

    if args.mask_instructions == 1:
        CustomDataset = InstructionDatasetMask
        customized_collate_fn = partial(custom_collcate_fn_mask, allowed_max_length=allowed_max_length, device=device)
    elif args.mask_instructions == 0:
        CustomDataset = InstructionDataset
        customized_collate_fn = partial(custom_collate_fn, allowed_max_length=allowed_max_length, device=device)
    
    # Load the data
    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)

    batch_size = args.batch_size
    train_loader, test_loader, val_loader = init_data_loaders(data, tokenizer, batch_size, CustomDataset, customized_collate_fn)
    print("Data loaded.")
    
    # Configure the model
    BASE_CONFIG = {
            "vocab_size": 50257,     # Vocabulary size
            "context_length": 1024,  # Context length
            "drop_rate": 0.0,        # Dropout rate
            "qkv_bias": True         # Query-key-value bias
    }
    model_configs = {
        "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    }
    BASE_CONFIG.update(model_configs[args.model_config])

    # Load the pretrained model
    ### START YOUR CODE ###
    model = GPTModel(BASE_CONFIG).to(device)
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    ### END YOUR CODE ###
    print("Pretrained model loaded.")

    # Training hyperparameters
    num_epochs = args.num_epochs
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)

    total_training_steps = num_epochs * len(train_loader)
    warmup_steps = max(1, int(total_training_steps * args.warmup_ratio))

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)

        progress = (current_step - warmup_steps) / max(1, total_training_steps - warmup_steps)
        return max(args.min_lr_ratio, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # Run SFT 
    ### START YOUR CODE ###
    # Main training loop
    criterion = torch.nn.CrossEntropyLoss()
    steps_seen, examples_seen, train_losses, val_losses, best_state_dict = train_model(
        model, optimizer, scheduler, criterion, device, num_epochs, train_loader, val_loader, args.val_interval
    )
    ### END YOUR CODE ###

    # Save the model
    ### START YOUR CODE ###
    torch.save(best_state_dict, args.save_path)
    ### END YOUR CODE ###

    # Plot the training and validation losses
    ### START YOUR CODE ###
    plot_losses(steps_seen, examples_seen, train_losses, val_losses)
    ### END YOUR CODE ###


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="/root/autodl-tmp/instruction-data.json")
    parser.add_argument("--model_config", type=str, choices=["124M", "355M"], default="355M")
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/gpt2-355M.pth")
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--val_interval", type=int, default=20)
    parser.add_argument("--save_path", type=str, default="/root/autodl-tmp/sft_model.pth")
    parser.add_argument("--mask_instructions", type=int, choices=[0, 1], default=0)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    main(args)

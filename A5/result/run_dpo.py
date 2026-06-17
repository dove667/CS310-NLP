"""
Direct Preference Optimization (DPO) training script.
Based on the dpo-from-scratch.ipynb notebook.
"""

import json
import os
import time
from functools import partial

import tiktoken
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.ticker import MaxNLocator
from utils import GPTModel
from torch.utils.data import DataLoader, Dataset

#####################################
# Dataset utilities
#####################################


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text

def format_response(response):
    """
    response: str, either entry['chosen'] or entry['rejected']
    """
    return f"\n\n### Response:\n{response}"


class PreferenceDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            ### START YOUR CODE ###
            prompt = format_input(entry)
            chosen = format_response(entry['chosen'])
            rejected = format_response(entry['rejected'])
            ### END YOUR CODE ###

            chosen_full_text = prompt + chosen
            rejected_full_text = prompt + rejected # 去掉重复的\n\n

            ### START YOUR CODE ###
            prompt_tokens = tokenizer.encode(prompt)
            chosen_full_tokens = tokenizer.encode(chosen_full_text)
            rejected_full_tokens = tokenizer.encode(rejected_full_text)
            ### END YOUR CODE ###

            self.encoded_texts.append(
                {
                    "prompt": prompt_tokens,
                    "chosen": chosen_full_tokens,
                    "rejected": rejected_full_tokens,
                }
            )

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id=50256,
    allowed_max_length=None,
    mask_prompt_tokens=True,
    device="cpu",
):
    batch_data = {
        "prompt": [],
        "chosen": [],
        "rejected": [],
        "rejected_mask": [],
        "chosen_mask": [],
    }

    max_length_common = 0
    if batch:
        for key in ["chosen", "rejected"]:
            current_max = max(len(item[key]) + 1 for item in batch)
            max_length_common = max(max_length_common, current_max)

    for item in batch:
        prompt = torch.tensor(item["prompt"])
        batch_data["prompt"].append(prompt)

        for key in ["chosen", "rejected"]:
            sequence = item[key]
            padded = sequence + [pad_token_id] * (max_length_common - len(sequence))
            mask = torch.ones(len(padded)).bool()
            mask[len(sequence) :] = False

            if mask_prompt_tokens:
                mask[: prompt.shape[0] + 6] = False

            batch_data[key].append(torch.tensor(padded))
            batch_data[f"{key}_mask"].append(mask)

    for key in ["chosen", "rejected", "chosen_mask", "rejected_mask"]:
        tensor_stack = torch.stack(batch_data[key])
        if allowed_max_length is not None:
            tensor_stack = tensor_stack[:, :allowed_max_length]
        batch_data[key] = tensor_stack.to(device)

    return batch_data


def init_data_loaders(data, tokenizer, batch_size, collate_fn):
    # Split data into train_data, test_data, val_data
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)  # 10% for testing
    val_portion = (
        len(data) - train_portion - test_portion
    )  # Remaining 5% for validation

    ### START YOUR CODE ###
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:train_portion + test_portion + val_portion]

    train_loader = DataLoader(
        PreferenceDataset(train_data, tokenizer),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        PreferenceDataset(test_data, tokenizer),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        PreferenceDataset(val_data, tokenizer),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    ### END YOUR CODE ###

    return train_loader, test_loader, val_loader


#####################################
# DPO Loss
#####################################


def compute_dpo_loss(
    model_chosen_logprobs,
    model_rejected_logprobs,
    reference_chosen_logprobs,
    reference_rejected_logprobs,
    beta=0.1,
):
    model_logratios = model_chosen_logprobs - model_rejected_logprobs
    reference_logratios = reference_chosen_logprobs - reference_rejected_logprobs
    logits = model_logratios - reference_logratios

    losses = -F.logsigmoid(beta * logits)

    chosen_rewards = (model_chosen_logprobs - reference_chosen_logprobs).detach()
    rejected_rewards = (model_rejected_logprobs - reference_rejected_logprobs).detach()

    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


def compute_logprobs(logits, labels, selection_mask=None):
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]

    log_probs = F.log_softmax(logits, dim=-1)

    selected_log_probs = torch.gather(
        input=log_probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)

    if selection_mask is not None:
        mask = selection_mask[:, 1:].clone().float()
        selected_log_probs = selected_log_probs * mask
        seq_log_prob = selected_log_probs.sum(-1) # 不是优化平均 token 概率，是序列的总 log 概率
        return seq_log_prob
    else:
        return selected_log_probs.sum(-1)


def compute_dpo_loss_batch(batch, policy_model, reference_model, beta):
    policy_chosen_log_probas = compute_logprobs(
        logits=policy_model(batch["chosen"]),
        labels=batch["chosen"],
        selection_mask=batch["chosen_mask"],
    )
    policy_rejected_log_probas = compute_logprobs(
        logits=policy_model(batch["rejected"]),
        labels=batch["rejected"],
        selection_mask=batch["rejected_mask"],
    )

    with torch.no_grad():
        ref_chosen_log_probas = compute_logprobs(
            logits=reference_model(batch["chosen"]),
            labels=batch["chosen"],
            selection_mask=batch["chosen_mask"],
        )
        ref_rejected_log_probas = compute_logprobs(
            logits=reference_model(batch["rejected"]),
            labels=batch["rejected"],
            selection_mask=batch["rejected_mask"],
        )

    loss, chosen_reward, rejected_reward = compute_dpo_loss(
        model_chosen_logprobs=policy_chosen_log_probas,
        model_rejected_logprobs=policy_rejected_log_probas,
        reference_chosen_logprobs=ref_chosen_log_probas,
        reference_rejected_logprobs=ref_rejected_log_probas,
        beta=beta,
    )
    return loss, chosen_reward, rejected_reward


#####################################
# Training
#####################################


def train_model_dpo_simple(
    policy_model,
    reference_model,
    train_loader,
    val_loader,
    optimizer,
    num_epochs,
    beta,
    eval_freq,
    checkpoint_dir=None,
    checkpoint_prefix="gpt2-355M-mask-dpo",
):
    tracking = {
        "train_losses": [],
        "train_reward_margins": [],
        "val_losses": [],
        "val_reward_margins": [],
        "train_steps": [],
        "val_steps": [],
        "train_tokens_seen": [],
        "val_tokens_seen": [],
    }
    tokens_seen, global_step = 0, -1

    for p in reference_model.parameters():
            p.requires_grad = False

    for epoch in range(num_epochs):
        policy_model.train()
        reference_model.eval()

        for batch in train_loader:
            global_step += 1
            loss, chosen_reward, rejected_reward = compute_dpo_loss_batch(
                batch=batch,
                policy_model=policy_model,
                reference_model=reference_model,
                beta=beta,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            effective_tokens = batch["chosen_mask"].sum().item() + batch["rejected_mask"].sum().item()
            tokens_seen += effective_tokens

            tracking["train_losses"].append(loss.item())
            tracking["train_reward_margins"].append(chosen_reward.item() - rejected_reward.item())
            tracking["train_steps"].append(global_step)
            tracking["train_tokens_seen"].append(tokens_seen)

            if global_step % eval_freq == 0:
                policy_model.eval()
                with torch.no_grad():
                    val_losses = []
                    val_reward_margins = []
                    for val_batch in val_loader:
                        val_loss, val_chosen_reward, val_rejected_reward = compute_dpo_loss_batch(
                            batch=val_batch,
                            policy_model=policy_model,
                            reference_model=reference_model,
                            beta=beta,
                        )
                        val_losses.append(val_loss.item())
                        val_reward_margins.append(val_chosen_reward.item() - val_rejected_reward.item())

                val_loss_mean = sum(val_losses) / len(val_losses)
                val_reward_margin_mean = sum(val_reward_margins) / len(val_reward_margins)

                tracking["val_losses"].append(val_loss_mean)
                tracking["val_reward_margins"].append(val_reward_margin_mean)
                tracking["val_steps"].append(global_step)
                tracking["val_tokens_seen"].append(tokens_seen)

                print(
                    f"Epoch {epoch+1}/{num_epochs}, Step {global_step}, "
                    f"Train Loss: {loss.item():.4f}, Val Loss: {val_loss_mean:.4f}, "
                    f"Train Reward Margin: {chosen_reward.item() - rejected_reward.item():.4f}, "
                    f"Val Reward Margin: {val_reward_margin_mean:.4f}"
                )
                
                policy_model.train()

        if checkpoint_dir is not None:
            checkpoint_path = os.path.join(
                checkpoint_dir, f"{checkpoint_prefix}-epoch{epoch + 1}.pth"
            )
            torch.save(policy_model.state_dict(), checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")

    return tracking


def plot_curves(
    train_steps,
    train_tokens_seen,
    train_values,
    val_steps,
    val_tokens_seen,
    val_values,
    label="loss",
):
    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(train_steps, train_values, label=f"Training {label}")
    if val_values:
        ax1.plot(val_steps, val_values, linestyle="-.", label=f"Validation {label}")

    ax1.set_xlabel("Steps")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax1.twiny()
    ax2.plot(train_tokens_seen, train_values, alpha=0)
    if val_values:
        ax2.plot(val_tokens_seen, val_values, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plt.savefig(f"{label}_plot.png", dpi=300)
    plt.show()


#####################################
# Main
#####################################

if __name__ == "__main__":
    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda:2")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    # Load dataset
    file_path = "instruction-data-with-preference.json"
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    print("Number of entries:", len(data))

    # Tokenizer and data loaders
    tokenizer = tiktoken.get_encoding("gpt2")

    customized_collate_fn = partial(
        custom_collate_fn,
        device=device,
        mask_prompt_tokens=True,
        allowed_max_length=1024,
    )
    batch_size = 8
    torch.manual_seed(123)

    # Initialize data loaders
    ### START YOUR CODE ###
    train_loader, test_loader, val_loader = init_data_loaders(data, tokenizer, batch_size, customized_collate_fn)
    ### END YOUR CODE ###

    # Configure the model
    BASE_CONFIG = {
        "vocab_size": 50257,  # Vocabulary size
        "context_length": 1024,  # Context length
        "drop_rate": 0.0,  # Dropout rate
        "qkv_bias": True,  # Query-key-value bias
    }
    model_configs = {
        "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    }
    BASE_CONFIG.update(model_configs["355M"])

    policy_model = GPTModel(BASE_CONFIG)
    reference_model = GPTModel(BASE_CONFIG)
    # Load policy and reference models
    ### START YOUR CODE ###
    state_dict = torch.load('/data1/zsh/models/gpt2-355M-sft-instruction-mask1.pth', map_location='cpu', weights_only=True)
    policy_model.load_state_dict(state_dict)
    reference_model.load_state_dict(state_dict)
    policy_model.to(device)
    reference_model.to(device)
    ### END YOUR CODE ###
    print("Pretrained model loaded.")
        
    # Training
    start_time = time.time()
    torch.manual_seed(123)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=5e-6, weight_decay=0.01)
    num_epochs = 3
    checkpoint_dir = "/data1/zsh/models"
    checkpoint_prefix = "gpt2-355M-mask-dpo"

    ### START YOUR CODE ###
    tracking = train_model_dpo_simple(
        policy_model,
        reference_model,
        train_loader,
        val_loader,
        optimizer,
        num_epochs,
        beta=0.1,
        eval_freq=10,
        checkpoint_dir=checkpoint_dir,
        checkpoint_prefix=checkpoint_prefix,
    )
    ### END YOUR CODE ###

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    # Save the policy model
    ### START YOUR CODE ###
    save_path = "/data1/zsh/models/gpt2-355M-mask-dpo.pth"
    torch.save(policy_model.state_dict(), save_path)
    ### END YOUR CODE ###
    print(f"Saved policy model to {save_path}")

    # Plot the loss and reward margin curves
    ### START YOUR CODE HERE ###
    plot_curves(
        tracking['train_steps'],
        tracking['train_tokens_seen'],
        tracking['train_losses'],
        tracking['val_steps'],
        tracking['val_tokens_seen'],
        tracking['val_losses'],
        label='loss',
    )

    plot_curves(
        tracking['train_steps'],
        tracking['train_tokens_seen'],
        tracking['train_reward_margins'],
        tracking['val_steps'],
        tracking['val_tokens_seen'],
        tracking['val_reward_margins'],
        label='reward_margin',
    )
    ### END YOUR CODE HERE ###

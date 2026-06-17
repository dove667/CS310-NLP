import argparse
import json
import torch
import tiktoken

from utils import GPTModel
from run_sft import format_input


def has_stop_suffix(generated_ids, stop_sequences):
    return any(
        len(generated_ids) >= len(stop_sequence)
        and generated_ids[-len(stop_sequence):] == stop_sequence
        for stop_sequence in stop_sequences
    )


def clean_response(text):
    for marker in ("\n\n###", "\n###"):
        if marker in text:
            text = text.split(marker, 1)[0]
    if "\n\n" in text:
        text = text.split("\n\n", 1)[0]
    return text.strip()


def generate(
    model,
    input_ids,
    max_new_tokens: int = 96,
    eos_token_id: int = 50256,
    stop_sequences=None,
):
    ### START YOUR CODE ###
    generated_ids = []
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Get the model's predictions for the next token
            idx_cond = input_ids[:, -context_size:]
            outputs = model(idx_cond)
            logits = outputs[:, -1, :]  # Get the logits for the last token
            next_token_id = torch.argmax(logits, dim=-1, keepdim=True)  # Get the predicted token id

            # Append the predicted token to the input_ids
            input_ids = torch.cat((input_ids, next_token_id), dim=1)

            # Store the generated token id
            token_id = next_token_id.item()
            if token_id == eos_token_id:
                break
            generated_ids.append(token_id)
            if stop_sequences is not None and has_stop_suffix(generated_ids, stop_sequences):
                generated_ids = generated_ids[:-len(stop_sequences[0])]
                break
    ### END YOUR CODE ###
    return generated_ids

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = tiktoken.get_encoding("gpt2")
    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)
    
    # Extract test data
    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    test_data = data[train_portion:train_portion + test_portion]
    print(f"Data loaded. Generating responses for {len(test_data)} test entries.")
    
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

    model = GPTModel(BASE_CONFIG).to(device)
    if args.sft_path:
        model.load_state_dict(torch.load(args.sft_path, map_location=device))
    print("Fine-tuned model loaded.")

    results = []
    for idx, entry in enumerate(test_data, start=1):
        prompt = format_input(entry) + "\n\n### Response:\n"
        input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)
        stop_sequences = [
            tokenizer.encode("\n\n###"),
            tokenizer.encode("\n###"),
        ]
        response = generate(
            model,
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            stop_sequences=stop_sequences,
        )
        model_response = clean_response(tokenizer.decode(response))
        result_entry = {
            "instruction": entry.get("instruction", ""),
            "input": entry.get("input", ""),
            "output": entry.get("output", ""),
            "model_response": model_response
        }
        results.append(result_entry)
        if idx % 10 == 0 or idx == len(test_data):
            print(f"Generated {idx}/{len(test_data)} responses", flush=True)
        
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"Generation completed. Results saved to {args.output}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate responses using a fine-tuned GPT model.")
    parser.add_argument("--data", type=str, default="/root/autodl-tmp/instruction-data.json", help="Path to the dataset JSON file.")
    parser.add_argument("--sft_path", type=str, default="/root/autodl-tmp/sft_model_mask.pth", help="Path to the fine-tuned model checkpoint.")
    parser.add_argument("--output", type=str, default="/root/autodl-tmp/responses_mask.json", help="Path to save the generated responses.")
    parser.add_argument("--model_config", type=str, choices=["124M", "355M"], default="355M", help="Model configuration to use.")
    parser.add_argument("--max_new_tokens", type=int, default=96, help="Maximum number of new tokens to generate.")
    args = parser.parse_args()
    main(args)

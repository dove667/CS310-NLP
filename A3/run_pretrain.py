# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

"""
Script for pretraining a small GPT-2 124M parameter model
on Chinese Wikipedia text data.

Before running this script, make sure you:
1. Extracted and preprocessed the text data
2. Trained a BPE tokenizer on the text data
"""

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import torch
from utils import (
    GPTModel,
    calc_loss_batch,
    count_tokens_in_bin,
    create_dataloader_from_bin,
    create_dataloader_v1,
    evaluate_model,
    plot_losses,
    tokenize_data_to_bin,
)


def create_dataloaders(
    train_data, test_data, tokenizer, batch_size, max_length, stride, num_workers=2
):
    """Create training and validation dataloaders from text data."""
    train_loader = create_dataloader_v1(
        train_data,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=True,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = create_dataloader_v1(
        test_data,
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=False,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def create_dataloaders_from_bin(
    train_token_bin, test_token_bin, batch_size, max_length, stride, num_workers=0
):
    """Create training and validation dataloaders from token binary files."""
    train_loader = create_dataloader_from_bin(
        train_token_bin,
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=True,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = create_dataloader_from_bin(
        test_token_bin,
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=False,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def convert_time(seconds):
    """Convert seconds to hours, minutes, seconds."""
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return int(hours), int(minutes), int(seconds)


def save_checkpoint_fp32(model, ckpt_path):
    """Save model checkpoint in fp32 regardless of training precision."""
    state_dict_fp32 = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    torch.save(state_dict_fp32, ckpt_path)


def train_model_simple(
    model,
    optimizer,
    device,
    n_epochs,
    eval_freq,
    eval_iter,
    output_dir,
    save_ckpt_freq,
    tokenizer,
    train_data,
    test_data,
    batch_size=1024,
    num_workers=0,
    train_token_bin=None,
    test_token_bin=None,
    rebuild_token_bins=False,
    warmup_steps=100,
    lr_decay_start_ratio=0.8,
    lr_hold_steps=None,
    min_lr_ratio=0.1,
    amp=False,
    amp_dtype="bf16",
):
    """
    Simple training loop for GPT model.
    
    Args:
        model: The GPT model to train
        optimizer: The optimizer
        device: Device to train on
        n_epochs: Number of epochs to train
        eval_freq: Evaluate every N steps
        eval_iter: Number of iterations for evaluation
        output_dir: Directory to save checkpoints
        save_ckpt_freq: Save checkpoint every N steps
        tokenizer: Tokenizer for encoding text
        train_data: Training data
        test_data: Validation data
        batch_size: Batch size for training
        num_workers: Number of DataLoader worker processes
        train_token_bin: Optional path to cached train token binary (.bin)
        test_token_bin: Optional path to cached test token binary (.bin)
        rebuild_token_bins: Whether to force rebuilding token binaries
        warmup_steps: Number of warmup steps for learning rate scheduling
        lr_decay_start_ratio: Fraction of total steps at which final decay starts
        lr_hold_steps: Optional explicit number of hold steps after warmup
        min_lr_ratio: Minimum learning rate ratio for cosine decay scheduling
        
    Returns:
        Tuple of (train_losses, val_losses, track_tokens_seen)
    """
    ### START YOUR CODE ###
    # Initialize tracking variables
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = 0
    start_time = time.time()
    
    # # TODO: Read the text data from data_path using read_data_from_path()
    # train_data = read_data_from_path(train_data)
    # test_data = read_data_from_path(test_data)
    # # TODO: Add <|endoftext|> token at the end if not present
    # train_data = train_data.strip() + " <|endoftext|>"
    # test_data = test_data.strip() + " <|endoftext|>"
    # # TODO: Create training and validation dataloaders using create_dataloaders()
    # train_loader, val_loader = create_dataloaders(
    #     train_data=train_data,
    #     test_data=test_data,
    if train_token_bin is None:
        train_token_bin = str(output_dir / "train_tokens_i32.bin")
    if test_token_bin is None:
        test_token_bin = str(output_dir / "test_tokens_i32.bin")

    if rebuild_token_bins or not os.path.exists(train_token_bin):
        print("Building train token cache...")
        train_token_count = tokenize_data_to_bin(train_data, tokenizer, train_token_bin)
    else:
        train_token_count = count_tokens_in_bin(train_token_bin)
        print(f"Using cached train token file: {train_token_bin}")

    if rebuild_token_bins or not os.path.exists(test_token_bin):
        print("Building test token cache...")
        test_token_count = tokenize_data_to_bin(test_data, tokenizer, test_token_bin)
    else:
        test_token_count = count_tokens_in_bin(test_token_bin)
        print(f"Using cached test token file: {test_token_bin}")

    # Create training and validation dataloaders from token bins.
    train_loader, val_loader = create_dataloaders_from_bin(
        train_token_bin=train_token_bin,
        test_token_bin=test_token_bin,
        batch_size=batch_size,
        max_length=model.pos_emb.num_embeddings,
        stride=model.pos_emb.num_embeddings // 2,  # Example stride  
        num_workers=num_workers,
    )
    # TODO: Print useful information (total batches, vocab size, context length, data size)
    print(f"Total training batches: {len(train_loader)}")
    print(f"Total validation batches: {len(val_loader)}")
    print(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}")
    print(f"Model context length: {model.pos_emb.num_embeddings}")
    print(f"Train token file: {train_token_bin}")
    print(f"Test token file: {test_token_bin}")
    print(f"Training tokens: {train_token_count}")
    print(f"Validation tokens: {test_token_count}")
    print(f"DataLoader num_workers: {num_workers}")

    use_amp = amp and device.type == "cuda"
    if use_amp and amp_dtype == "bf16" and not torch.cuda.is_bf16_supported():
        print("Warning: bf16 not supported on this GPU, falling back to fp16.")
        amp_dtype = "fp16"

    amp_torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == "fp16")

    total_steps = n_epochs * len(train_loader)
    if total_steps > 0 and warmup_steps >= total_steps:
        warmup_steps = max(0, total_steps - 1)
        print(f"Warning: warmup_steps is too large, adjusted to {warmup_steps}")

    lr_decay_start_ratio = np.clip(lr_decay_start_ratio, 0.0, 1.0)
    min_lr_ratio = np.clip(min_lr_ratio, 0.0, 1.0)

    if total_steps > 0:
        decay_start_step = int(total_steps * lr_decay_start_ratio)
        decay_start_step = int(np.clip(decay_start_step, warmup_steps, total_steps))

        if lr_hold_steps is not None:
            lr_hold_steps = max(0, int(lr_hold_steps))
            decay_start_step = min(total_steps, warmup_steps + lr_hold_steps)
    else:
        decay_start_step = 0

    def lr_lambda(current_step):
        if total_steps <= 0:
            return 1.0

        # Warmup: linearly increase from 0 to 1.
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)

        # Hold: keep base LR constant after warmup.
        if current_step < decay_start_step:
            return 1.0

        # Final cosine decay from 1.0 to min_lr_ratio.
        decay_steps = np.max([1, total_steps - decay_start_step])
        progress = float(current_step - decay_start_step) / float(decay_steps)
        progress = np.clip(progress, 0.0, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    print(
        f"LR schedule enabled: base_lr={optimizer.param_groups[0]['lr']:.2e}, "
        f"warmup_steps={warmup_steps}, decay_start_step={decay_start_step}, "
        f"total_steps={total_steps}, "
        f"min_lr_ratio={min_lr_ratio:.3f}"
    )
    print(f"AMP enabled: {use_amp}, amp_dtype: {amp_dtype}")
    # TODO: Implement the training loop
    # For each epoch:
    #   - Set model to train mode
    #   - Iterate through train_loader batches
    #   - For each batch:
    #     * Zero gradients
    #     * Calculate loss using calc_loss_batch()
    #     * Backward pass
    #     * Optimizer step
    #     * Update tokens_seen and global_step
    #     * If global_step % eval_freq == 0: evaluate and record losses
    #     * If global_step % save_ckpt_freq == 0: save checkpoint
    print("Starting training...")
    try:
        for epoch in range(n_epochs):
            model.train()
            for input_batch, target_batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_torch_dtype,
                    enabled=use_amp,
                ):
                    loss = calc_loss_batch(input_batch, target_batch, model, device)

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                scheduler.step()
                
                tokens_seen += input_batch.numel()  # Update tokens seen
                global_step += 1
                
                if global_step % eval_freq == 0:
                    with torch.no_grad():
                        train_loss, val_loss = evaluate_model(
                            model, train_loader, val_loader, device, eval_iter
                        )
                        train_losses.append(train_loss)
                        val_losses.append(val_loss)
                        track_tokens_seen.append(tokens_seen)
                        elapsed_time = time.time() - start_time
                        current_lr = optimizer.param_groups[0]["lr"]
                        print(
                            f"Epoch {epoch+1}/{n_epochs}, Step {global_step}, "
                            f"LR: {current_lr:.2e}, Train Loss: {train_loss:.4f}, "
                            f"Val Loss: {val_loss:.4f}, Tokens Seen: {tokens_seen}, "
                            f"Elapsed Time: {convert_time(elapsed_time)}"
                        )
                
                if global_step % save_ckpt_freq == 0:
                    ckpt_path = output_dir / f"model_epoch{epoch+1}_step{global_step}.pth"
                    save_checkpoint_fp32(model, ckpt_path)
                    print(f"Saved checkpoint: {ckpt_path}")
    # TODO: Handle KeyboardInterrupt to save interrupted checkpoint
    except KeyboardInterrupt:
        ckpt_path = output_dir / f"model_interrupted.pth"
        save_checkpoint_fp32(model, ckpt_path)
        print(f"Saved interrupted checkpoint at epoch {epoch+1}_step{global_step}: {ckpt_path}")
    
    # TODO: Save final checkpoint
    ckpt_path = output_dir / f"model_final.pth"
    save_checkpoint_fp32(model, ckpt_path)
    print(f"Saved final checkpoint: {ckpt_path}")
    
    ### END YOUR CODE ###
    
    return train_losses, val_losses, track_tokens_seen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="GPT Model Training Configuration",
    )

    parser.add_argument(
        "--train_data",
        type=str,
        default="wikizh_train.txt",
        help="Path to the training data file or directory containing .txt files (e.g., data/wiki_zh_2019.txt or data/wiki_zh_2019/)",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default="wikizh_test.txt",
        help="Path to the test data file or directory containing .txt files (e.g., data/wiki_zh_2019.txt or data/wiki_zh_2019/)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="model_checkpoints",
        help="Directory where the model checkpoints will be saved",
    )
    parser.add_argument(
        "--n_epochs", type=int, default=1, help="Number of epochs to train the model"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="wikizh_tokenizer_from_scratch.json",
        help="Path to the tokenizer JSON file (e.g., tokenizer/wikizh_tokenizer_whitespace.json)",
    )
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=100,
        help="Frequency of evaluations during training (in steps)",
    )
    parser.add_argument(
        "--save_ckpt_freq",
        type=int,
        default=10_000,
        help="Frequency of saving model checkpoints during training (in steps)",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-4, help="Learning rate for the optimizer"
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=300,
        help="Number of warmup steps before hold+final cosine decay",
    )
    parser.add_argument(
        "--lr_decay_start_ratio",
        type=float,
        default=0.85,
        help="Fraction of total steps where final LR decay begins (three-stage schedule)",
    )
    parser.add_argument(
        "--lr_hold_steps",
        type=int,
        default=None,
        help="Optional explicit hold steps after warmup; overrides --lr_decay_start_ratio",
    )
    parser.add_argument(
        "--min_lr_ratio",
        type=float,
        default=0.1,
        help="Minimum LR ratio relative to --lr for cosine decay",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed precision training on CUDA",
    )
    parser.add_argument(
        "--amp_dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16"],
        help="AMP datatype on CUDA",
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size for training"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader worker processes (use 0 to avoid fork-related OOM)",
    )
    parser.add_argument(
        "--train_token_bin",
        type=str,
        default=None,
        help="Optional train token cache file (.bin); if missing it will be created",
    )
    parser.add_argument(
        "--test_token_bin",
        type=str,
        default=None,
        help="Optional test token cache file (.bin); if missing it will be created",
    )
    parser.add_argument(
        "--rebuild_token_bins",
        action="store_true",
        help="Force rebuild train/test token cache files",
    )
    parser.add_argument(
        "--vocab_size", type=int, default=52000, help="Vocabulary size (should match tokenizer)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Uses a very small model for debugging purposes",
    )

    args = parser.parse_args()

    # Set model configuration
    if args.debug:
        GPT_CONFIG_124M = {
            "vocab_size": args.vocab_size,
            "context_length": 10,
            "emb_dim": 12,
            "n_heads": 2,
            "n_layers": 2,
            "drop_rate": 0.0,
            "qkv_bias": False,
        }
    else:
        GPT_CONFIG_124M = {
            "vocab_size": args.vocab_size,  # Should match tokenizer vocab size
            "context_length": 1024,  # Context length
            "emb_dim": 768,  # Embedding dimension
            "n_heads": 12,  # Number of attention heads
            "n_layers": 12,  # Number of layers
            "drop_rate": 0.1,  # Dropout rate
            "qkv_bias": False,  # Query-key-value bias
        }

    # Load tokenizer
    print(f"Loading tokenizer from: {args.tokenizer}")
    tokenizer = Tokenizer.from_file(args.tokenizer)
    
    # Verify vocab size matches
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != args.vocab_size:
        print(f"Warning: Tokenizer vocab size ({actual_vocab_size}) doesn't match --vocab_size ({args.vocab_size})")
        print(f"Updating model config to use vocab size: {actual_vocab_size}")
        GPT_CONFIG_124M["vocab_size"] = actual_vocab_size

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_capability = torch.cuda.get_device_capability(0)
        bf16_supported = torch.cuda.is_bf16_supported()
        print(f"GPU name: {gpu_name}")
        print(f"GPU compute capability: {gpu_capability[0]}.{gpu_capability[1]}")
        print(f"GPU bf16 supported: {bf16_supported}")
    
    # Initialize model
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints will be saved to: {output_dir.absolute()}")

    # Train model
    print("\nStarting training...")
    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        optimizer=optimizer,
        device=device,
        n_epochs=args.n_epochs,
        eval_freq=args.eval_freq,
        eval_iter=5,
        output_dir=output_dir,
        save_ckpt_freq=args.save_ckpt_freq,
        tokenizer=tokenizer,
        train_data=args.train_data,
        test_data=args.test_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_token_bin=args.train_token_bin,
        test_token_bin=args.test_token_bin,
        rebuild_token_bins=args.rebuild_token_bins,
        warmup_steps=args.warmup_steps,
        lr_decay_start_ratio=args.lr_decay_start_ratio,
        lr_hold_steps=args.lr_hold_steps,
        min_lr_ratio=args.min_lr_ratio,
        amp=args.amp,
        amp_dtype=args.amp_dtype,
    )

    ### START YOUR CODE ###
    # TODO: Plot losses if train_losses is not empty
    # Hint: Use torch.linspace to create epochs_tensor and call plot_losses()
    if train_losses:
        epochs_tensor = torch.linspace(0, len(train_losses) - 1, steps=len(train_losses))
        plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
    # TODO: Save the final model to output_dir / "model_final.pth"
    # Already saved in train_model_simple() at the end of training
    ### END YOUR CODE ###
    
    # Print GPU memory usage if CUDA is available
    if torch.cuda.is_available():
        print(f"Maximum GPU memory allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    
    print("Training completed!")

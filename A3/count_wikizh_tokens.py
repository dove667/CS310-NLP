import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from tokenizers import Tokenizer


@dataclass
class SplitStats:
    name: str
    characters: int = 0
    utf8_bytes: int = 0
    total_tokens: int = 0
    unique_tokens: int = 0
    tokens_per_character: float = 0.0

def analyze_split(
    name: str,
    file_path: Path,
    tokenizer: Tokenizer,
    progress_every: int,
):
    stats = SplitStats(name=name)
    unique_ids = set()
    processed_lines = 0

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            processed_lines += 1
            text = line.rstrip("\n")
            encoded = tokenizer.encode(text)
            ids = encoded.ids

            stats.characters += len(text)
            stats.utf8_bytes += len(text.encode("utf-8"))
            stats.total_tokens += len(ids)
            unique_ids.update(ids)

            if progress_every > 0 and processed_lines % progress_every == 0:
                print(
                    f"[{name}] processed {processed_lines} lines, "
                    f"total_tokens={stats.total_tokens}"
                )

    stats.unique_tokens = len(unique_ids)
    if stats.characters > 0:
        stats.tokens_per_character = stats.total_tokens / stats.characters

    return stats, unique_ids


def pretty_print_stats(stats: SplitStats):
    print(f"\n===== {stats.name} =====")
    print(f"characters: {stats.characters}")
    print(f"utf8_bytes: {stats.utf8_bytes}")
    print(f"total_tokens: {stats.total_tokens}")
    print(f"unique_tokens: {stats.unique_tokens}")
    print(f"tokens_per_character: {stats.tokens_per_character:.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Encode wikizh train/test data and report token statistics."
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="wikizh_tokenizer_from_scratch.json",
        help="Path to tokenizer json file.",
    )
    parser.add_argument(
        "--train",
        type=str,
        default="wikizh_train.txt",
        help="Path to train file.",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="wikizh_test.txt",
        help="Path to test file.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=200000,
        help="Print progress every N processed lines. Set <=0 to disable.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="stats.json",
        help="Optional path to save all statistics in JSON.",
    )
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)

    train_file = Path(args.train)
    test_file = Path(args.test)
    if not train_file.is_file():
        raise FileNotFoundError(f"Train file not found: {train_file}")
    if not test_file.is_file():
        raise FileNotFoundError(f"Test file not found: {test_file}")

    train_stats, train_unique_ids = analyze_split(
        name="train",
        file_path=train_file,
        tokenizer=tokenizer,
        progress_every=args.progress_every,
    )
    test_stats, test_unique_ids = analyze_split(
        name="test",
        file_path=test_file,
        tokenizer=tokenizer,
        progress_every=args.progress_every,
    )

    combined_unique_ids = train_unique_ids | test_unique_ids

    all_stats = {
        "train": asdict(train_stats),
        "test": asdict(test_stats),
        "combined": {
            "total_tokens": train_stats.total_tokens + test_stats.total_tokens,
            "unique_tokens": len(combined_unique_ids),
        },
    }

    pretty_print_stats(train_stats)

    pretty_print_stats(test_stats)

    print("\n===== combined =====")
    print(f"total_tokens(train+test): {all_stats['combined']['total_tokens']}")
    print(f"unique_tokens(train+test): {all_stats['combined']['unique_tokens']}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_stats, f, ensure_ascii=False, indent=2)
        print(f"Saved stats JSON to: {args.json_out}")


if __name__ == "__main__":
    main()
import json
import random
from pathlib import Path

def iter_wiki_files(root: Path):
    # Keep traversal stable; randomness is controlled by selected entry indices.
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path

def count_entries(data_root: Path) -> int:
    total = 0
    for file_path in iter_wiki_files(data_root):
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += 1
    return total

def merge_text(obj: dict) -> str:
    title = obj.get("title", "")
    text = obj.get("text", "")
    if title and text:
        return f"{title}\n{text}"
    return title or text

def split_and_write(data_root: Path, train_path: Path, test_path: Path, test_indices: set[int]):
    idx = 0
    train_count = 0
    test_count = 0

    with train_path.open("w", encoding="utf-8") as train_f, test_path.open("w", encoding="utf-8") as test_f:
        for file_path in iter_wiki_files(data_root):
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    merged = merge_text(obj)
                    target = test_f if idx in test_indices else train_f
                    target.write(merged)
                    target.write("\n\n")

                    if idx in test_indices:
                        test_count += 1
                    else:
                        train_count += 1
                    idx += 1

    return train_count, test_count

def main():
    base_dir = Path(__file__).resolve().parent
    data_root = base_dir / "wiki_zh"
    train_path = base_dir / "wikizh_train.txt"
    test_path = base_dir / "wikizh_test.txt"

    total = count_entries(data_root)
    test_size = int(total * 0.1)

    random.seed(42)
    test_indices = set(random.sample(range(total), k=test_size))

    train_count, test_count = split_and_write(data_root, train_path, test_path, test_indices)

    print(f"Total entries: {total}")
    print(f"Train entries: {train_count}")
    print(f"Test entries: {test_count}")
    print(f"Saved train file: {train_path}")
    print(f"Saved test file: {test_path}")


if __name__ == "__main__":
    main()

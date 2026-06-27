import argparse
import random
import re
import urllib.request
from pathlib import Path

from .tokenizer import SimpleBertTokenizer


WIKITEXT_URL = (
    "https://raw.githubusercontent.com/pytorch/examples/main/"
    "word_language_model/data/wikitext-2/train.txt"
)


def download_wikitext(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    train_file = output_dir / "wiki.train.raw"

    if not train_file.exists():
        print(f"Downloading {WIKITEXT_URL}")
        urllib.request.urlretrieve(WIKITEXT_URL, train_file)

    return train_file


def load_sentences(path: Path, limit: int | None = None) -> list[str]:
    sentences: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("="):
            continue

        for sentence in re.split(r"(?<=[.!?])\s+", line):
            sentence = sentence.strip()
            if len(sentence.split()) >= 4:
                sentences.append(sentence)
                if limit is not None and len(sentences) >= limit:
                    return sentences

    return sentences


def write_sentences(sentences: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sentences) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare WikiText-2 for tiny BERT.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-sentences", type=int, default=20000)
    parser.add_argument("--max-vocab-size", type=int, default=8000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.val_ratio < 0.5:
        raise ValueError("--val-ratio must be between 0.0 and 0.5")

    train_file = download_wikitext(args.raw_dir)
    sentences = load_sentences(train_file, limit=args.max_sentences)
    random.Random(args.seed).shuffle(sentences)
    val_size = max(2, int(len(sentences) * args.val_ratio))
    val_sentences = sentences[:val_size]
    train_sentences = sentences[val_size:]

    tokenizer = SimpleBertTokenizer.build(
        train_sentences,
        max_vocab_size=args.max_vocab_size,
        min_freq=args.min_freq,
    )

    write_sentences(sentences, args.processed_dir / "sentences.txt")
    write_sentences(train_sentences, args.processed_dir / "train_sentences.txt")
    write_sentences(val_sentences, args.processed_dir / "val_sentences.txt")
    tokenizer.save(args.processed_dir / "vocab.json")

    print(f"Prepared {len(sentences)} sentences")
    print(f"Train sentences: {len(train_sentences)}")
    print(f"Val sentences: {len(val_sentences)}")
    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Saved to: {args.processed_dir}")


if __name__ == "__main__":
    main()

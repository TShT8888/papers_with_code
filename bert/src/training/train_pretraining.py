import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from losses import BertPreTrainingLoss
from models import BertForPreTraining
from training import BertPreTrainingCollator, BertPreTrainingDataset, SimpleBertTokenizer


def load_sentences(path: Path, limit: int | None = None) -> list[str]:
    sentences = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        return sentences[:limit]
    return sentences


def resolve_split_path(data_dir: Path, split: str) -> Path:
    split_path = data_dir / f"{split}_sentences.txt"
    if split_path.exists():
        return split_path
    return data_dir / "sentences.txt"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny BERT with MLM + NSP.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--limit-sentences", type=int, default=5000)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--intermediate-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: BertForPreTraining,
    loss_fn: BertPreTrainingLoss,
    dataloader: DataLoader,
    device: torch.device,
    max_steps: int,
) -> tuple[float, float, float]:
    model.eval()
    total_loss_sum = 0.0
    mlm_loss_sum = 0.0
    nsp_loss_sum = 0.0
    steps = 0

    for batch in dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        prediction_scores, seq_relationship_score = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"],
        )
        total_loss, masked_lm_loss, next_sentence_loss = loss_fn(
            prediction_scores=prediction_scores,
            masked_lm_labels=batch["masked_lm_labels"],
            seq_relationship_score=seq_relationship_score,
            next_sentence_labels=batch["next_sentence_labels"],
        )

        total_loss_sum += total_loss.item()
        mlm_loss_sum += masked_lm_loss.item()
        nsp_loss_sum += next_sentence_loss.item()
        steps += 1

        if steps >= max_steps:
            break

    model.train()
    return total_loss_sum / steps, mlm_loss_sum / steps, nsp_loss_sum / steps


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    tokenizer = SimpleBertTokenizer.load(args.data_dir / "vocab.json")
    train_sentences = load_sentences(
        resolve_split_path(args.data_dir, "train"),
        limit=args.limit_sentences,
    )
    val_sentences = load_sentences(
        resolve_split_path(args.data_dir, "val"),
        limit=max(100, args.batch_size * args.eval_steps),
    )

    train_dataset = BertPreTrainingDataset(
        sentences=train_sentences,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    val_dataset = BertPreTrainingDataset(
        sentences=val_sentences,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    collator = BertPreTrainingCollator(tokenizer=tokenizer)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    device = get_device()
    model = BertForPreTraining(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        intermediate_dim=args.intermediate_dim,
        max_position_embeddings=args.max_length,
        dropout=args.dropout,
    ).to(device)
    loss_fn = BertPreTrainingLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    model.train()
    running_loss = 0.0
    step = 0
    progress = tqdm(total=args.max_steps, desc=f"training on {device}")

    while step < args.max_steps:
        for batch in train_dataloader:
            batch = {key: value.to(device) for key, value in batch.items()}
            prediction_scores, seq_relationship_score = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                token_type_ids=batch["token_type_ids"],
            )
            total_loss, masked_lm_loss, next_sentence_loss = loss_fn(
                prediction_scores=prediction_scores,
                masked_lm_labels=batch["masked_lm_labels"],
                seq_relationship_score=seq_relationship_score,
                next_sentence_labels=batch["next_sentence_labels"],
            )

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            step += 1
            running_loss += total_loss.item()
            progress.update(1)

            if step % args.log_every == 0:
                avg_loss = running_loss / args.log_every
                progress.write(
                    f"step={step} train_loss={avg_loss:.4f} "
                    f"mlm={masked_lm_loss.item():.4f} nsp={next_sentence_loss.item():.4f}"
                )
                running_loss = 0.0

            if args.eval_every > 0 and step % args.eval_every == 0:
                val_loss, val_mlm_loss, val_nsp_loss = evaluate(
                    model=model,
                    loss_fn=loss_fn,
                    dataloader=val_dataloader,
                    device=device,
                    max_steps=args.eval_steps,
                )
                progress.write(
                    f"step={step} val_loss={val_loss:.4f} "
                    f"val_mlm={val_mlm_loss:.4f} val_nsp={val_nsp_loss:.4f}"
                )

            if step >= args.max_steps:
                break

    progress.close()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.checkpoint_dir / "tiny_bert_pretraining.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "args": vars(args),
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()

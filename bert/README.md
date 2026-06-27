# BERT

Reproduction workspace for the BERT architecture.

## Environment

Create and activate the local environment from this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run tests:

```bash
pytest
```

## Tiny Pretraining Run

This project includes a small MLM + NSP training loop for checking that the BERT
implementation can actually learn.

Prepare WikiText-2:

```bash
python -m training.prepare_data \
  --max-sentences 20000 \
  --max-vocab-size 8000 \
  --val-ratio 0.1
```

Run a tiny BERT:

```bash
python -m training.train_pretraining \
  --max-steps 100 \
  --batch-size 16 \
  --max-length 64 \
  --hidden-dim 64 \
  --num-layers 2 \
  --num-heads 4 \
  --intermediate-dim 128 \
  --log-every 10 \
  --eval-every 50 \
  --eval-steps 10
```

The trainer prints:

```text
step=10 train_loss=... mlm=... nsp=...
step=50 val_loss=... val_mlm=... val_nsp=...
```

The checkpoint is saved to:

```text
checkpoints/tiny_bert_pretraining.pt
```

For a very quick smoke test:

```bash
python -m training.prepare_data --max-sentences 1000 --max-vocab-size 2000
python -m training.train_pretraining \
  --max-steps 20 \
  --batch-size 8 \
  --limit-sentences 800 \
  --hidden-dim 32 \
  --num-layers 1 \
  --num-heads 4 \
  --intermediate-dim 64 \
  --max-length 48 \
  --log-every 5 \
  --eval-every 10 \
  --eval-steps 3
```

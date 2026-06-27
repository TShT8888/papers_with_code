import torch

from training.prepare_data import write_sentences
from training.train_pretraining import load_sentences, resolve_split_path
from training import BertPreTrainingCollator, BertPreTrainingDataset, SimpleBertTokenizer


def make_tokenizer() -> SimpleBertTokenizer:
    return SimpleBertTokenizer(
        {
            "[PAD]": 0,
            "[UNK]": 1,
            "[CLS]": 2,
            "[SEP]": 3,
            "[MASK]": 4,
            "hello": 5,
            "world": 6,
            "next": 7,
            "sentence": 8,
        }
    )


def test_tokenizer_encodes_sentence_pair_with_bert_special_tokens():
    tokenizer = make_tokenizer()

    input_ids, token_type_ids, attention_mask = tokenizer.encode_pair(
        "hello world",
        "next sentence",
        max_length=8,
    )

    assert input_ids == [2, 5, 6, 3, 7, 8, 3, 0]
    assert token_type_ids == [0, 0, 0, 0, 1, 1, 1, 0]
    assert attention_mask == [1, 1, 1, 1, 1, 1, 1, 0]


def test_dataset_returns_mlm_nsp_inputs_before_dynamic_masking():
    tokenizer = make_tokenizer()
    dataset = BertPreTrainingDataset(
        sentences=["hello world", "next sentence", "hello sentence"],
        tokenizer=tokenizer,
        max_length=8,
    )

    item = dataset[0]

    assert set(item) == {
        "input_ids",
        "token_type_ids",
        "attention_mask",
        "next_sentence_labels",
    }
    assert item["input_ids"].shape == (8,)
    assert item["next_sentence_labels"].item() in {0, 1}


def test_collator_masks_only_real_non_special_tokens():
    tokenizer = make_tokenizer()
    collator = BertPreTrainingCollator(tokenizer=tokenizer, mlm_probability=1.0)
    examples = [
        {
            "input_ids": torch.tensor([2, 5, 6, 3, 0]),
            "token_type_ids": torch.tensor([0, 0, 0, 0, 0]),
            "attention_mask": torch.tensor([1, 1, 1, 1, 0]),
            "next_sentence_labels": torch.tensor(0),
        }
    ]

    batch = collator(examples)

    assert batch["masked_lm_labels"][0, 0].item() == -100
    assert batch["masked_lm_labels"][0, 3].item() == -100
    assert batch["masked_lm_labels"][0, 4].item() == -100
    assert batch["masked_lm_labels"][0, 1].item() == 5
    assert batch["masked_lm_labels"][0, 2].item() == 6


def test_training_uses_split_files_when_they_exist(tmp_path):
    write_sentences(["train one", "train two"], tmp_path / "train_sentences.txt")
    write_sentences(["fallback one"], tmp_path / "sentences.txt")

    split_path = resolve_split_path(tmp_path, "train")

    assert split_path == tmp_path / "train_sentences.txt"
    assert load_sentences(split_path) == ["train one", "train two"]

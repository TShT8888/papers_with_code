import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from .tokenizer import SimpleBertTokenizer


class BertPreTrainingDataset(Dataset):
    def __init__(
        self,
        sentences: list[str],
        tokenizer: SimpleBertTokenizer,
        max_length: int = 64,
    ) -> None:
        if len(sentences) < 2:
            raise ValueError("BertPreTrainingDataset needs at least two sentences")

        self.sentences = sentences
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.sentences) - 1

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        first_sentence = self.sentences[index]

        if random.random() < 0.5:
            second_sentence = self.sentences[index + 1]
            next_sentence_label = 0
        else:
            random_index = random.randrange(len(self.sentences))
            second_sentence = self.sentences[random_index]
            next_sentence_label = 1

        input_ids, token_type_ids, attention_mask = self.tokenizer.encode_pair(
            first_sentence,
            second_sentence,
            max_length=self.max_length,
        )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "token_type_ids": torch.tensor(token_type_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "next_sentence_labels": torch.tensor(next_sentence_label, dtype=torch.long),
        }


@dataclass
class BertPreTrainingCollator:
    tokenizer: SimpleBertTokenizer
    mlm_probability: float = 0.15

    def __call__(self, examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        batch = {
            key: torch.stack([example[key] for example in examples])
            for key in examples[0]
        }
        input_ids, labels = self.mask_tokens(batch["input_ids"])
        batch["input_ids"] = input_ids
        batch["masked_lm_labels"] = labels
        return batch

    def mask_tokens(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        labels = input_ids.clone()
        probability_matrix = torch.full(labels.shape, self.mlm_probability)

        special_tokens_mask = (
            (input_ids == self.tokenizer.pad_token_id)
            | (input_ids == self.tokenizer.cls_token_id)
            | (input_ids == self.tokenizer.sep_token_id)
        )
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()

        for row_idx in range(masked_indices.size(0)):
            if masked_indices[row_idx].any():
                continue
            candidate_indices = (~special_tokens_mask[row_idx]).nonzero(as_tuple=False).flatten()
            if len(candidate_indices) > 0:
                selected_index = candidate_indices[
                    torch.randint(len(candidate_indices), size=(1,)).item()
                ]
                masked_indices[row_idx, selected_index] = True

        labels[~masked_indices] = -100

        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids = input_ids.clone()
        input_ids[indices_replaced] = self.tokenizer.mask_token_id

        indices_random = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        random_words = torch.randint(self.tokenizer.vocab_size, labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]

        return input_ids, labels

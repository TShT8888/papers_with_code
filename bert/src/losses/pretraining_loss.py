import torch
import torch.nn as nn


class BertPreTrainingLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.masked_lm_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        self.next_sentence_loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        prediction_scores: torch.Tensor,
        masked_lm_labels: torch.Tensor,
        seq_relationship_score: torch.Tensor,
        next_sentence_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vocab_size = prediction_scores.size(-1)
        masked_lm_loss = self.masked_lm_loss_fn(
            prediction_scores.reshape(-1, vocab_size),
            masked_lm_labels.reshape(-1),
        )

        next_sentence_loss = self.next_sentence_loss_fn(
            seq_relationship_score.reshape(-1, 2),
            next_sentence_labels.reshape(-1),
        )
        return masked_lm_loss + next_sentence_loss, masked_lm_loss, next_sentence_loss

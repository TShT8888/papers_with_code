import torch
import torch.nn.functional as F

from losses import BertPreTrainingLoss


def test_pretraining_loss_ignores_unmasked_mlm_positions():
    loss_fn = BertPreTrainingLoss()
    prediction_scores = torch.tensor(
        [
            [
                [10.0, 0.0, 0.0],
                [0.0, 10.0, 0.0],
            ]
        ]
    )
    masked_lm_labels = torch.tensor([[0, -100]])
    seq_relationship_score = torch.tensor([[0.0, 2.0]])
    next_sentence_labels = torch.tensor([1])

    total_loss, masked_lm_loss, next_sentence_loss = loss_fn(
        prediction_scores=prediction_scores,
        masked_lm_labels=masked_lm_labels,
        seq_relationship_score=seq_relationship_score,
        next_sentence_labels=next_sentence_labels,
    )

    expected_mlm_loss = F.cross_entropy(
        prediction_scores[:, :1].reshape(-1, 3),
        torch.tensor([0]),
    )
    expected_nsp_loss = F.cross_entropy(seq_relationship_score, next_sentence_labels)

    assert torch.allclose(masked_lm_loss, expected_mlm_loss)
    assert torch.allclose(next_sentence_loss, expected_nsp_loss)
    assert torch.allclose(total_loss, expected_mlm_loss + expected_nsp_loss)

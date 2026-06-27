import pytest
import torch

from models import BertPooler


def test_pooler_applies_dense_tanh_to_first_token_only():
    pooler = BertPooler(hidden_dim=3)
    pooler.dense.weight.data = torch.eye(3)
    pooler.dense.bias.data = torch.zeros(3)

    last_hidden_state = torch.tensor(
        [
            [
                [1.0, 2.0, 3.0],
                [100.0, 100.0, 100.0],
            ],
            [
                [5.0, 6.0, 7.0],
                [200.0, 200.0, 200.0],
            ],
        ]
    )

    output = pooler(last_hidden_state)

    expected = torch.tanh(
        torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [5.0, 6.0, 7.0],
            ]
        )
    )
    assert torch.allclose(output, expected)


def test_pooler_rejects_invalid_hidden_dim():
    with pytest.raises(ValueError, match="hidden_dim must be positive"):
        BertPooler(hidden_dim=0)

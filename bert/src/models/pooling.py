import torch
import torch.nn as nn


class BertPooler(nn.Module):
    def __init__(self, hidden_dim: int, pooling_mode: str = "cls"):
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        if pooling_mode not in ("cls", "mean"):
            raise ValueError(
                f"Unknown pooling mode: {pooling_mode}"
            )

        self.pooling_mode = pooling_mode
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Tanh()

    def forward(self, last_hidden_state: torch.Tensor):
        # last_hidden_state: [batch_size, seq_len, hidden_dim]

        if self.pooling_mode == "cls":
            state = last_hidden_state[:, 0]
        else:
            state = last_hidden_state.mean(dim=1)

        return self.activation(self.linear(state))
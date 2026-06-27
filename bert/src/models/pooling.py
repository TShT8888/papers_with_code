import torch
import torch.nn as nn


class BertPooler(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()

        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")

        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.Tanh()

    def forward(
        self,
        last_hidden_state: torch.Tensor,
    ) -> torch.Tensor:
        first_token_tensor = last_hidden_state[:, 0]
        return self.activation(self.dense(first_token_tensor))

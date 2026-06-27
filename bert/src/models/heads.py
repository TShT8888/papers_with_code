import torch
import torch.nn as nn

from .encoder import BertEncoder


class BertPredictionHeadTransform(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        layer_norm_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(hidden_dim, eps=layer_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.activation(hidden_states)
        return self.layer_norm(hidden_states)


class BertLMPredictionHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        word_embedding_weight: nn.Parameter,
        layer_norm_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.transform = BertPredictionHeadTransform(
            hidden_dim=hidden_dim,
            layer_norm_eps=layer_norm_eps,
        )
        self.decoder = nn.Linear(hidden_dim, vocab_size, bias=False)
        # BERT ties the MLM decoder matrix with the input token embedding matrix.
        self.decoder.weight = word_embedding_weight
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.transform(hidden_states)
        return self.decoder(hidden_states) + self.bias


class BertNSPHead(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.seq_relationship = nn.Linear(hidden_dim, 2)

    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        return self.seq_relationship(pooled_output)


class BertPreTrainingHeads(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        word_embedding_weight: nn.Parameter,
        layer_norm_eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.predictions = BertLMPredictionHead(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            word_embedding_weight=word_embedding_weight,
            layer_norm_eps=layer_norm_eps,
        )
        self.seq_relationship = BertNSPHead(hidden_dim=hidden_dim)

    def forward(
        self,
        sequence_output: torch.Tensor,
        pooled_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prediction_scores = self.predictions(sequence_output)
        seq_relationship_score = self.seq_relationship(pooled_output)
        return prediction_scores, seq_relationship_score


class BertForPreTraining(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 768,
        layer_norm_eps: float = 1e-12,
        **kwargs,
    ) -> None:
        super().__init__()
        kwargs.pop("add_pooling_layer", None)
        self.bert = BertEncoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            layer_norm_eps=layer_norm_eps,
            add_pooling_layer=True,
            **kwargs,
        )
        self.cls = BertPreTrainingHeads(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            word_embedding_weight=self.bert.embeddings.word_embeddings.weight,
            layer_norm_eps=layer_norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = outputs["last_hidden_state"]
        pooled_output = outputs["pooler_output"]

        if pooled_output is None:
            raise RuntimeError("BertForPreTraining requires a pooler for the NSP head")

        return self.cls(sequence_output, pooled_output)

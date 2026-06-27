import torch

from models import BertForPreTraining, BertLMPredictionHead, BertNSPHead


def test_mlm_head_ties_decoder_weights_to_word_embeddings():
    embedding = torch.nn.Embedding(5, 3)
    head = BertLMPredictionHead(
        hidden_dim=3,
        vocab_size=5,
        word_embedding_weight=embedding.weight,
    )

    assert head.decoder.weight is embedding.weight


def test_nsp_head_maps_pooled_output_to_two_sentence_labels():
    head = BertNSPHead(hidden_dim=4)
    pooled_output = torch.randn(3, 4)

    logits = head(pooled_output)

    assert logits.shape == (3, 2)


def test_pretraining_model_returns_mlm_and_nsp_scores():
    model = BertForPreTraining(
        vocab_size=11,
        hidden_dim=4,
        num_layers=1,
        num_heads=2,
        intermediate_dim=8,
        dropout=0.0,
    )
    input_ids = torch.tensor(
        [
            [1, 2, 3],
            [4, 5, 0],
        ]
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1],
            [1, 1, 0],
        ]
    )

    prediction_scores, seq_relationship_score = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert prediction_scores.shape == (2, 3, 11)
    assert seq_relationship_score.shape == (2, 2)
    assert model.cls.predictions.decoder.weight is model.bert.embeddings.word_embeddings.weight

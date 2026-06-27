import torch

from models import BertEncoder
from models.encoder import BertEmbeddings, BertSelfAttention


def test_self_attention_matches_manual_scaled_dot_product_attention():
    attention = BertSelfAttention(hidden_dim=2, num_heads=1, dropout=0.0)
    attention.query.weight.data = torch.eye(2)
    attention.key.weight.data = torch.eye(2)
    attention.value.weight.data = torch.eye(2)
    attention.query.bias.data.zero_()
    attention.key.bias.data.zero_()
    attention.value.bias.data.zero_()

    hidden_states = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])

    output = attention(hidden_states)

    scores = torch.matmul(hidden_states, hidden_states.transpose(-1, -2)) / (2**0.5)
    probs = torch.softmax(scores, dim=-1)
    expected = torch.matmul(probs, hidden_states)
    assert torch.allclose(output, expected)


def test_self_attention_mask_blocks_masked_key_tokens():
    attention = BertSelfAttention(hidden_dim=2, num_heads=1, dropout=0.0)
    attention.query.weight.data = torch.eye(2)
    attention.key.weight.data = torch.eye(2)
    attention.value.weight.data = torch.eye(2)
    attention.query.bias.data.zero_()
    attention.key.bias.data.zero_()
    attention.value.bias.data.zero_()

    hidden_states = torch.tensor([[[1.0, 0.0], [0.0, 10.0]]])
    attention_mask = torch.tensor([[[[0.0, torch.finfo(torch.float32).min]]]])

    output = attention(hidden_states, attention_mask=attention_mask)

    expected = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    assert torch.allclose(output, expected)


def test_embeddings_sum_word_position_and_token_type_then_layer_norm():
    embeddings = BertEmbeddings(
        vocab_size=4,
        hidden_dim=2,
        max_position_embeddings=4,
        type_vocab_size=2,
        dropout=0.0,
    )
    embeddings.word_embeddings.weight.data = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )
    embeddings.position_embeddings.weight.data = torch.tensor(
        [
            [0.5, 1.0],
            [1.5, 2.0],
            [2.5, 3.0],
            [3.5, 4.0],
        ]
    )
    embeddings.token_type_embeddings.weight.data = torch.tensor(
        [
            [0.0, 0.5],
            [2.0, 3.0],
        ]
    )

    input_ids = torch.tensor([[1, 2]])
    token_type_ids = torch.tensor([[0, 1]])

    output = embeddings(input_ids=input_ids, token_type_ids=token_type_ids)

    summed = torch.tensor([[[1.5, 3.5], [6.5, 9.0]]])
    expected = embeddings.layer_norm(summed)
    assert torch.allclose(output, expected)


def test_encoder_can_disable_pooler_for_token_level_tasks():
    encoder = BertEncoder(
        vocab_size=10,
        hidden_dim=4,
        num_layers=1,
        num_heads=2,
        intermediate_dim=8,
        dropout=0.0,
        add_pooling_layer=False,
    )
    input_ids = torch.tensor([[1, 2, 3]])

    outputs = encoder(input_ids=input_ids)

    assert outputs["pooler_output"] is None
    assert outputs["last_hidden_state"].shape == (1, 3, 4)


def test_encoder_keeps_masked_padding_from_changing_real_tokens():
    encoder = BertEncoder(
        vocab_size=10,
        hidden_dim=4,
        num_layers=1,
        num_heads=2,
        intermediate_dim=8,
        dropout=0.0,
        add_pooling_layer=False,
    )
    encoder.eval()

    input_ids_a = torch.tensor([[1, 2, 0]])
    input_ids_b = torch.tensor([[1, 2, 9]])
    attention_mask = torch.tensor([[1, 1, 0]])

    output_a = encoder(input_ids=input_ids_a, attention_mask=attention_mask)[
        "last_hidden_state"
    ]
    output_b = encoder(input_ids=input_ids_b, attention_mask=attention_mask)[
        "last_hidden_state"
    ]

    assert torch.allclose(output_a[:, :2], output_b[:, :2], atol=1e-5)

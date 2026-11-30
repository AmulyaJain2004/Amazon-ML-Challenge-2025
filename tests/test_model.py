import torch

from smart_pricing import AttentionBiLSTM


def tiny_model():
    return AttentionBiLSTM(
        vocab_size=100,
        embed_dim=16,
        lstm_hidden=8,
        numeric_size=12,
        numeric_hidden=8,
        dense_post_concat=16,
    )


def test_forward_shape():
    model = tiny_model()

    text = torch.randint(0, 100, (4, 20))
    numeric = torch.randn(4, 12)

    output = model(text, numeric)

    assert output.shape == (4,)
    assert torch.isfinite(output).all()


def test_padding_embedding_is_zero():
    model = tiny_model()

    assert torch.all(model.embedding.weight[0] == 0)


def test_attention_dimensions():
    model = tiny_model()

    assert model.attn.in_features == 16
    assert model.attn.out_features == 1
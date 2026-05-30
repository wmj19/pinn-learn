import torch

from pinn_learn.models import MLP


def test_mlp_maps_batch_to_expected_output_shape():
    model = MLP([2, 8, 8, 1])
    x = torch.randn(5, 2)

    y = model(x)

    assert y.shape == (5, 1)


def test_mlp_rejects_unknown_activation():
    try:
        MLP([1, 4, 1], activation="unknown")
    except ValueError as exc:
        assert "activation" in str(exc)
    else:
        raise AssertionError("MLP should reject unknown activations")

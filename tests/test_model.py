import torch

from sleep_n1.model import N1SpectralTemporalNet


def test_model_forward_shapes():
    model = N1SpectralTemporalNet(base_channels=8, hidden_dim=16, context_layers=1, use_spectral=True)
    x = torch.randn(2, 5, 1, 3000)
    out = model(x)
    assert out["stage_logits"].shape == (2, 5)
    assert out["transition_logits"].shape == (2, 2)

import torch

from tensorspec.core.ml.ssl.lejepa import lejepa_loss, sigreg


def test_sigreg_gaussian_beats_collapsed_and_has_grad():
    torch.manual_seed(0)
    gauss = torch.randn(64, 8)
    collapsed = torch.ones(64, 8)
    g = sigreg(gauss, global_step=0, num_slices=32)
    c = sigreg(collapsed, global_step=0, num_slices=32)
    assert g.ndim == 0 and c.ndim == 0
    assert float(g) < float(c)

    x = gauss.clone().requires_grad_(True)
    sigreg(x, global_step=1, num_slices=16).backward()
    assert x.grad is not None
    assert float(x.grad.abs().sum()) > 0.0


def test_lejepa_loss_matches_two_global_view_formula_and_grads_both_sides():
    torch.manual_seed(0)
    z1 = torch.randn(8, 4, requires_grad=True)
    z2 = torch.randn(8, 4, requires_grad=True)
    pred = 0.5 * (z1 - z2).pow(2).sum(dim=-1).mean()
    got = lejepa_loss(z1, z2, global_step=3, lambd=0.0, num_slices=8)
    assert torch.allclose(got, pred)

    z1b = z1.detach().clone().requires_grad_(True)
    z2b = z2.detach().clone().requires_grad_(True)
    lejepa_loss(z1b, z2b, global_step=3, lambd=0.02, num_slices=8).backward()
    assert z1b.grad is not None and z2b.grad is not None
    assert float(z1b.grad.abs().sum()) > 0.0
    assert float(z2b.grad.abs().sum()) > 0.0

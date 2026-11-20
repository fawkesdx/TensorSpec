import torch

from tensorspec.core.ml.ssl.lejepa import (
    _sphere_marginal_cf,
    _KNOTS,
    lejepa_loss,
    lejepa_terms,
    lejepa_terms3,
    sigreg,
    susreg,
    to_sphere,
    variance_floor,
)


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


def test_sphere_marginal_cf_is_exact_at_k3_and_near_gaussian_at_large_k():
    # k=3: one coordinate of a uniform unit vector is uniform on [-1, 1];
    # scaled by sqrt(3) its CF is sin(sqrt(3) t) / (sqrt(3) t).
    t = _KNOTS
    got = _sphere_marginal_cf(3)
    with np.errstate(invalid="ignore", divide="ignore"):
        exact = np.where(t == 0, 1.0, np.sin(np.sqrt(3) * t) / (np.sqrt(3) * t))
    assert np.allclose(got, exact, atol=5e-4)
    assert abs(got[8] - 1.0) < 1e-6
    # large k: the scaled marginal approaches the standard normal.
    big = _sphere_marginal_cf(384)
    assert np.max(np.abs(big - np.exp(-0.5 * t * t))) < 2e-2
    assert np.max(np.abs(_sphere_marginal_cf(8) - np.exp(-0.5 * t * t))) > 5e-2


def test_to_sphere_rows_have_norm_sqrt_k():
    x = torch.randn(16, 8) * 7.0
    z = to_sphere(x)
    assert torch.allclose(z.norm(dim=1), torch.full((16,), 8**0.5))


def test_susreg_prefers_uniform_sphere_is_scale_invariant_and_has_grad():
    torch.manual_seed(0)
    uniform = torch.randn(256, 8)
    collapsed = torch.ones(256, 8)
    plane = torch.randn(256, 8)
    plane[:, 2:] = 0.0
    u = susreg(uniform, global_step=0, num_slices=64)
    c = susreg(collapsed, global_step=0, num_slices=64)
    p = susreg(plane, global_step=0, num_slices=64)
    assert float(u) < float(p) < float(c)
    assert torch.allclose(u, susreg(3.0 * uniform, global_step=0, num_slices=64), rtol=1e-4, atol=1e-6)

    x = uniform.clone().requires_grad_(True)
    susreg(x, global_step=1, num_slices=16).backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0.0


def test_lejepa_terms_susreg_is_on_the_sphere_floor_included():
    torch.manual_seed(0)
    z1 = torch.randn(8, 4)
    z2 = torch.randn(8, 4)
    loss, pred, reg, _ = lejepa_terms(z1, z2, global_step=2, lambd=0.5, num_slices=8, reg="susreg")
    loss_s, pred_s, reg_s, _ = lejepa_terms(5.0 * z1, 0.2 * z2, global_step=2, lambd=0.5, num_slices=8, reg="susreg")
    assert torch.allclose(loss, loss_s, rtol=1e-4, atol=1e-6)
    cos = torch.nn.functional.cosine_similarity(z1, z2, dim=1)
    assert torch.allclose(pred, 4.0 * (1.0 - cos).mean(), atol=1e-5)
    # the floor is computed on the projected rows, so it is scale-invariant too
    _, _, _, floor = lejepa_terms(z1, z2, global_step=2, var_weight=1.0, reg="susreg")
    _, _, _, floor_s = lejepa_terms(5.0 * z1, 0.2 * z2, global_step=2, var_weight=1.0, reg="susreg")
    assert torch.allclose(floor, floor_s, rtol=1e-4, atol=1e-6)
    assert torch.allclose(floor, 0.5 * (variance_floor(to_sphere(z1)) + variance_floor(to_sphere(z2))))
    try:
        lejepa_terms(z1, z2, global_step=2, reg="other")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown reg must raise")
    # the default path is unchanged
    old, _, _, _ = lejepa_terms(z1, z2, global_step=2, lambd=0.02, num_slices=8)
    assert torch.allclose(old, lejepa_loss(z1, z2, global_step=2, lambd=0.02, num_slices=8))


def test_variance_floor_is_uphill_at_a_point_and_quiet_on_a_unit_cloud():
    point = torch.zeros(32, 8)
    assert float(variance_floor(point)) > 0.9

    near = (1e-3 * torch.randn(32, 8)).requires_grad_(True)
    before = float(near.detach().std())
    variance_floor(near).backward()
    assert near.grad is not None
    assert float(near.grad.abs().sum()) > 0.0
    with torch.no_grad():
        near -= near.grad
    assert float(near.std()) > before

    cloud = torch.randn(256, 8)
    assert float(variance_floor(cloud)) < 0.1


def test_three_view_prediction_is_the_mean_of_the_pairs():
    torch.manual_seed(0)
    views = [torch.randn(6, 4) for _ in range(3)]
    pairs = []
    for i, left in enumerate(views):
        for right in views[i + 1 :]:
            pairs.append(0.5 * (left - right).pow(2).sum(dim=-1).mean())
    expected = torch.stack(pairs).mean()
    loss, pred, _, _ = lejepa_terms3(*views, global_step=1, lambd=0.0, num_slices=4, var_weight=0.0)
    assert torch.allclose(pred, expected)
    assert torch.allclose(loss, expected)
    same = torch.zeros(6, 4)
    _, pred_same, _, _ = lejepa_terms3(same, same, same, global_step=1, lambd=0.0, num_slices=4)
    assert float(pred_same) == 0.0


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


import numpy as np

from tensorspec.core.ml.ssl.lejepa import FrameIndex, crop_pair, good_view_pairs


def _frames():
    frames = []
    for y, x in ((0, 0), (0, 1)):
        for defl in range(4):
            frames.append(FrameIndex("scan", y, x, defl))
    return frames


def test_good_view_pairs_skip_defl_zero_and_held_out():
    frames = _frames()
    rng = np.random.default_rng(0)
    pairs = good_view_pairs(frames, held_out_defl=3, drop_defl=0, rng=rng)
    assert pairs
    assert pairs == good_view_pairs(
        frames, held_out_defl=3, drop_defl=0, rng=np.random.default_rng(0)
    )
    for i, j in pairs:
        a, b = frames[i], frames[j]
        assert (a.source_id, a.y, a.x) == (b.source_id, b.y, b.x)
        assert a.defl != b.defl
        assert a.defl in (1, 2) and b.defl in (1, 2)
    try:
        good_view_pairs(frames, held_out_defl=0, drop_defl=0, rng=rng)
    except ValueError:
        pass
    else:
        raise AssertionError("held_out_defl equal to drop_defl must raise")


def test_crop_pair_is_two_windows():
    rng = np.random.default_rng(1)
    image = np.arange(64, dtype=np.float32).reshape(8, 8)
    a, b = crop_pair(image, 3, rng)
    assert a.shape == (3, 3) and b.shape == (3, 3)

    def is_window(crop):
        for y in range(6):
            for x in range(6):
                if np.array_equal(crop, image[y : y + 3, x : x + 3]):
                    return True
        return False

    assert is_window(a) and is_window(b)
    try:
        crop_pair(image, 9, rng)
    except ValueError:
        pass
    else:
        raise AssertionError("crop larger than the image must raise")


from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def _plant():
    rng = np.random.default_rng(0)
    n_xy, n_defl, n_domain = 64, 5, 4
    domain = rng.integers(0, n_domain, size=n_xy)
    coeff = np.array([0.2, -1.0, 0.0, 1.0, 1.7], dtype=np.float32)
    feats = np.zeros((n_xy, n_defl, n_domain + 1), dtype=np.float32)
    for i in range(n_xy):
        feats[i, :, domain[i]] = 1.0
        feats[i, :, n_domain] = coeff * 5.0
    return torch.from_numpy(feats), domain


def _fit(pair_fn, reg="sigreg"):
    torch.manual_seed(0)
    feats, domain = _plant()
    layer = torch.nn.Linear(5, 4, bias=False)
    opt = torch.optim.AdamW(layer.parameters(), lr=0.05)
    train_defls = (1, 2, 3)
    for step in range(400):
        z1, z2 = pair_fn(layer, feats, train_defls, step)
        loss = lejepa_loss(z1, z2, step, lambd=0.05, num_slices=32, reg=reg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return layer, feats, domain


def _good_pair(layer, feats, train_defls, step):
    a = train_defls[step % 3]
    b = train_defls[(step + 1) % 3]
    return layer(feats[:, a]), layer(feats[:, b])


def _bad_pair(layer, feats, train_defls, step):
    base = feats[:, train_defls[step % 3]]
    noise = 0.01 * torch.randn_like(base)
    return layer(base + noise), layer(base - noise)


def test_good_views_drop_the_cut_and_keep_the_held_out_domain():
    good, feats, domain = _fit(_good_pair)
    bad, _, _ = _fit(_bad_pair)
    with torch.no_grad():
        good_cut = float(good.weight[:, 4:].norm())
        good_dom = float(good.weight[:, :4].norm())
        bad_cut = float(bad.weight[:, 4:].norm())
        held = good(feats[:, 4]).numpy()
    assert good_cut < 0.1 * good_dom
    assert bad_cut > good_cut
    labels = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(held)
    assert adjusted_rand_score(domain, labels) >= 0.9


def test_susreg_good_views_also_drop_the_cut_and_keep_the_held_out_domain():
    good, feats, domain = _fit(_good_pair, reg="susreg")
    with torch.no_grad():
        good_cut = float(good.weight[:, 4:].norm())
        good_dom = float(good.weight[:, :4].norm())
        held = good(feats[:, 4]).numpy()
    assert good_cut < 0.1 * good_dom
    labels = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(held)
    assert adjusted_rand_score(domain, labels) >= 0.9

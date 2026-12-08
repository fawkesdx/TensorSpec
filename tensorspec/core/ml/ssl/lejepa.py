"""Two-view LeJEPA: identity predictor plus single-process SIGReg or SUSReg.

SIGReg (Balestriero & LeCun, arXiv:2511.08544) pulls the embedding cloud toward
an isotropic Gaussian. SUSReg (SPHERE-JEPA, arXiv:2605.26900) pulls unit-norm
embeddings toward the uniform distribution on the sphere. Both are the same
sliced Epps-Pulley test against a different one-dimensional null.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch


_KNOTS = np.linspace(-5.0, 5.0, 17)


def _random_directions(k: int, num_slices: int, global_step: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(global_step))
    direction = torch.randn(k, num_slices, generator=gen)
    return direction / direction.norm(p=2, dim=0).clamp_min(1e-8)


def _sketched_cf_test(
    x: torch.Tensor, global_step: int, num_slices: int, null_cf: torch.Tensor
) -> torch.Tensor:
    """Sliced Epps-Pulley statistic of x against a 1-D null, Gaussian weight."""
    # shortcut: single process, no all_reduce; add it when a DDP trainer exists.
    if x.ndim != 2:
        raise ValueError("x must be (N, K)")
    n, k = x.shape
    if n < 2:
        raise ValueError("sketched test needs at least 2 rows")
    direction = _random_directions(k, num_slices, global_step).to(
        device=x.device, dtype=x.dtype
    )
    t = torch.as_tensor(_KNOTS, device=x.device, dtype=x.dtype)
    weight = torch.exp(-0.5 * t.square())
    projected = (x @ direction).unsqueeze(2) * t
    empirical = torch.exp(1j * projected).mean(dim=0)
    err = (empirical - null_cf).abs().square() * weight
    integrated = torch.trapezoid(err.real, t, dim=-1) * n
    return integrated.mean()


def sigreg(x: torch.Tensor, global_step: int, num_slices: int = 256) -> torch.Tensor:
    """Epps–Pulley SIGReg, mean over random slices. x is (N, K)."""
    if x.ndim != 2:
        raise ValueError("x must be (N, K)")
    t = torch.as_tensor(_KNOTS, device=x.device, dtype=x.dtype)
    return _sketched_cf_test(x, global_step, num_slices, torch.exp(-0.5 * t.square()))


@lru_cache(maxsize=None)
def _sphere_marginal_cf(k: int) -> np.ndarray:
    """Characteristic function at _KNOTS of sqrt(k) * <u, e> for u uniform on S^(k-1).

    One coordinate of a uniform unit vector in R^k has density proportional to
    (1 - s^2)^((k-3)/2) on [-1, 1]; scaled by sqrt(k) it has unit variance.
    The CF is a normalised Bessel function; integrating the density is simpler
    and float64-safe for any k.
    """
    k = int(k)
    if k < 3:
        raise ValueError("SUSReg needs K >= 3")
    root = float(np.sqrt(k))
    s = np.linspace(-root, root, 8001)
    density = np.clip(1.0 - s * s / k, 0.0, None) ** ((k - 3) / 2.0)
    ds = s[1] - s[0]
    density = density / (density.sum() * ds)
    cf = (density[None, :] * np.cos(_KNOTS[:, None] * s[None, :])).sum(axis=1) * ds
    return cf


def to_sphere(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rows rescaled to norm sqrt(K): unit direction, Gaussian-comparable scale."""
    if x.ndim != 2:
        raise ValueError("x must be (N, K)")
    k = x.shape[1]
    return x * (float(np.sqrt(k)) / x.norm(p=2, dim=1, keepdim=True).clamp_min(eps))


def susreg(x: torch.Tensor, global_step: int, num_slices: int = 256) -> torch.Tensor:
    """Sketched uniform-spherical regularisation (SPHERE-JEPA). x is (N, K).

    Rows are normalised inside, so the statistic is scale-invariant; pair it
    with a prediction term on the same normalised rows (see lejepa_terms).
    """
    if x.ndim != 2:
        raise ValueError("x must be (N, K)")
    k = x.shape[1]
    null_cf = torch.as_tensor(_sphere_marginal_cf(k), device=x.device, dtype=x.dtype)
    return _sketched_cf_test(to_sphere(x), global_step, num_slices, null_cf)


REGULARIZERS = ("sigreg", "susreg")


def _prepare(views: tuple[torch.Tensor, ...], reg: str, var_weight: float):
    del var_weight  # kept in the signature for callers; see note below
    if reg not in REGULARIZERS:
        raise ValueError(f"reg must be one of {REGULARIZERS}")
    if reg == "susreg":
        # The variance floor stays valid here: the uniform law on the sphere of
        # radius sqrt(K) has unit variance per dimension, so the floor is its
        # second-moment condition on the projected rows. It is needed: the
        # sketched CF gradient on a tight cap is mostly common-mode (a rigid
        # translation) and does not spread the cloud on its own.
        return tuple(to_sphere(z) for z in views), susreg
    return views, sigreg


def variance_floor(
    x: torch.Tensor, target: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    """Pull per-dimension std to target from both sides.

    A one-sided hinge turns off once the cloud is wide, and the prediction
    term then shrinks it back to a point. The squared gap stays on.
    """
    if x.ndim != 2:
        raise ValueError("x must be (N, K)")
    if x.shape[0] < 2:
        raise ValueError("variance floor needs at least 2 rows")
    std = torch.sqrt(x.var(dim=0, unbiased=False) + eps)
    return (std - float(target)).square().mean()


def lejepa_terms(
    z1: torch.Tensor,
    z2: torch.Tensor,
    global_step: int,
    lambd: float = 0.02,
    num_slices: int = 256,
    var_weight: float = 0.0,
    reg: str = "sigreg",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prediction, regulariser, variance floor, and the sum. No stop-grad.

    reg="susreg" first rescales both views to radius sqrt(K), so the prediction
    term is K * (1 - cos) and cannot be satisfied by shrinking norms.
    """
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError("z1 and z2 must both be (B, K)")
    if not 0.0 <= float(lambd) <= 1.0:
        raise ValueError("lambd must be in [0, 1]")
    if float(var_weight) < 0.0:
        raise ValueError("var_weight must be >= 0")
    (z1, z2), reg_fn = _prepare((z1, z2), reg, var_weight)
    pred = 0.5 * (z1 - z2).pow(2).sum(dim=-1).mean()
    reg = 0.5 * (
        reg_fn(z1, global_step, num_slices) + reg_fn(z2, global_step, num_slices)
    )
    floor = 0.5 * (variance_floor(z1) + variance_floor(z2))
    loss = (1.0 - lambd) * pred + lambd * reg + float(var_weight) * floor
    return loss, pred, reg, floor


def lejepa_terms3(
    z1: torch.Tensor,
    z2: torch.Tensor,
    z3: torch.Tensor,
    global_step: int,
    lambd: float = 0.02,
    num_slices: int = 256,
    var_weight: float = 0.0,
    reg: str = "sigreg",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three views of one cube. Pairwise identity, regulariser, variance floor."""
    if z1.ndim != 2 or z1.shape != z2.shape or z1.shape != z3.shape:
        raise ValueError("z1, z2, z3 must all be (B, K)")
    if not 0.0 <= float(lambd) <= 1.0:
        raise ValueError("lambd must be in [0, 1]")
    if float(var_weight) < 0.0:
        raise ValueError("var_weight must be >= 0")
    views, reg_fn = _prepare((z1, z2, z3), reg, var_weight)
    pairs = []
    for i, left in enumerate(views):
        for right in views[i + 1 :]:
            pairs.append(0.5 * (left - right).pow(2).sum(dim=-1).mean())
    pred = torch.stack(pairs).mean()
    reg = torch.stack([reg_fn(z, global_step, num_slices) for z in views]).mean()
    floor = torch.stack([variance_floor(z) for z in views]).mean()
    loss = (1.0 - lambd) * pred + lambd * reg + float(var_weight) * floor
    return loss, pred, reg, floor


def lejepa_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    global_step: int,
    lambd: float = 0.02,
    num_slices: int = 256,
    var_weight: float = 0.0,
    reg: str = "sigreg",
) -> torch.Tensor:
    """Eq. (6) for two global views, plus the regulariser on each view. No stop-grad."""
    loss, _, _, _ = lejepa_terms(
        z1,
        z2,
        global_step,
        lambd=lambd,
        num_slices=num_slices,
        var_weight=var_weight,
        reg=reg,
    )
    return loss


@dataclass(frozen=True)
class FrameIndex:
    source_id: str
    y: int
    x: int
    defl: int


def good_view_pairs(
    frames,
    *,
    held_out_defl: int,
    drop_defl: int = 0,
    rng: np.random.Generator,
    pairs_per_point: int = 1,
) -> list[tuple[int, int]]:
    """Two distinct deflector slices of one (source, y, x)."""
    if int(held_out_defl) == int(drop_defl):
        raise ValueError("held_out_defl and drop_defl must differ")
    if pairs_per_point < 1:
        raise ValueError("pairs_per_point must be >= 1")
    groups: dict[tuple[str, int, int], list[int]] = {}
    for index, frame in enumerate(frames):
        if frame.defl in (int(held_out_defl), int(drop_defl)):
            continue
        key = (frame.source_id, int(frame.y), int(frame.x))
        groups.setdefault(key, []).append(index)
    pairs: list[tuple[int, int]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        pool = np.asarray(members, dtype=np.int64)
        for _ in range(pairs_per_point):
            picked = rng.choice(pool, size=2, replace=False)
            pairs.append((int(picked[0]), int(picked[1])))
    return pairs


def crop_pair(
    image: np.ndarray, crop: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Two independent crops of one 2D frame. Bad-view control."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError("image must be (H, W)")
    height, width = arr.shape
    crop = int(crop)
    if crop < 1 or crop > height or crop > width:
        raise ValueError("crop exceeds image")

    def one() -> np.ndarray:
        y = int(rng.integers(0, height - crop + 1))
        x = int(rng.integers(0, width - crop + 1))
        return arr[y : y + crop, x : x + crop].copy()

    return one(), one()

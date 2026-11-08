"""Two-view LeJEPA: identity predictor plus single-process SIGReg."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def sigreg(x: torch.Tensor, global_step: int, num_slices: int = 256) -> torch.Tensor:
    """Epps–Pulley SIGReg, mean over random slices. x is (N, K)."""
    # shortcut: single process, no all_reduce; add it when a DDP trainer exists.
    if x.ndim != 2:
        raise ValueError("x must be (N, K)")
    n, k = x.shape
    if n < 2:
        raise ValueError("SIGReg needs at least 2 rows")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(global_step))
    direction = torch.randn(k, num_slices, generator=gen)
    direction = direction / direction.norm(p=2, dim=0).clamp_min(1e-8)
    direction = direction.to(device=x.device, dtype=x.dtype)
    t = torch.linspace(-5, 5, 17, device=x.device, dtype=x.dtype)
    cf = torch.exp(-0.5 * t.square())
    projected = (x @ direction).unsqueeze(2) * t
    empirical = torch.exp(1j * projected).mean(dim=0)
    err = (empirical - cf).abs().square() * cf
    integrated = torch.trapezoid(err.real, t, dim=-1) * n
    return integrated.mean()


def lejepa_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    global_step: int,
    lambd: float = 0.02,
    num_slices: int = 256,
) -> torch.Tensor:
    """Eq. (6) for two global views, plus SIGReg on each view. No stop-grad."""
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError("z1 and z2 must both be (B, K)")
    if not 0.0 <= float(lambd) <= 1.0:
        raise ValueError("lambd must be in [0, 1]")
    pred = 0.5 * (z1 - z2).pow(2).sum(dim=-1).mean()
    reg = 0.5 * (
        sigreg(z1, global_step, num_slices) + sigreg(z2, global_step, num_slices)
    )
    return (1.0 - lambd) * pred + lambd * reg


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

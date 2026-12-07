"""Matplotlib rendering of ab-initio (QE bands.x / projwfc.x) band structures.

``draw_qe_bands(ax, run, ...)`` takes the dict returned by
``core.dft.qe_bands_io.load_qe_band_run`` (plus optional fat-band weights from
``group_weights``) and draws E - E_F versus the path distance, with fat bands as scaled
scatter markers per group, spin-z colouring for noncollinear ``lsigma`` runs, and
high-symmetry ticks when node positions / labels are given.
"""
from __future__ import annotations

import numpy as np

FAT_COLOURS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#e377c2")


def draw_qe_bands(
    ax,
    run: dict,
    *,
    fat: dict | None = None,
    fat_scale: float = 40.0,
    spin: bool = False,
    emin: float | None = None,
    emax: float | None = None,
    node_pos=None,
    node_labels=None,
    line_colour: str = "0.25",
    title: str | None = None,
):
    """Draw the band run on ``ax``. Returns the list of legend handles created."""
    k = np.asarray(run["k_dist"], float)
    e = np.asarray(run["E"], float)
    ef = run.get("fermi")
    ef = 0.0 if ef is None else float(ef)
    es = e - ef
    handles = []

    sigma = run.get("sigma_z") if spin else None
    if sigma is not None and np.shape(sigma) == es.shape:
        from matplotlib.collections import LineCollection

        sig = np.clip(np.asarray(sigma, float), -1, 1)
        for b in range(es.shape[1]):
            pts = np.column_stack([k, es[:, b]]).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            lc = LineCollection(segs, cmap="coolwarm", norm=__import__("matplotlib").colors.Normalize(-1, 1), linewidths=1.2)
            lc.set_array(0.5 * (sig[:-1, b] + sig[1:, b]))
            ax.add_collection(lc)
        handles.append(lc)
        ax.figure.colorbar(lc, ax=ax, label=r"$\langle\sigma_z\rangle$", fraction=0.04, pad=0.02)
    else:
        for b in range(es.shape[1]):
            (ln,) = ax.plot(k, es[:, b], color=line_colour, linewidth=0.9, zorder=1,
                            label="QE bands" if b == 0 else None)
        handles.append(ln)

    if fat:
        for i, (label, w) in enumerate(fat.items()):
            w = np.asarray(w, float)
            if w.shape != es.shape:
                continue
            colour = FAT_COLOURS[i % len(FAT_COLOURS)]
            kk = np.repeat(k[:, None], es.shape[1], axis=1)
            mask = w > 0.02
            sc = ax.scatter(kk[mask], es[mask], s=fat_scale * w[mask], color=colour, alpha=0.55,
                            linewidths=0, zorder=2, label=label)
            handles.append(sc)

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1, zorder=0)
    if node_pos is not None and len(node_pos):
        for x in node_pos:
            ax.axvline(x, color="0.6", linewidth=0.6, zorder=0)
        if node_labels is not None and len(node_labels) == len(node_pos):
            ax.set_xticks(list(node_pos))
            ax.set_xticklabels(list(node_labels))
    ax.set_xlim(float(k.min()), float(k.max()))
    lo = float(np.nanmin(es)) if emin is None else emin
    hi = float(np.nanmax(es)) if emax is None else emax
    ax.set_ylim(lo, hi)
    ax.set_ylabel(r"E $-$ E$_F$ (eV)")
    ax.set_xlabel("k-path")
    if title:
        ax.set_title(title)
    if len(handles) > 1 or fat:
        ax.legend(loc="upper right", frameon=False, fontsize=8, markerscale=1.0)
    return handles

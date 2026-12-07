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


def draw_planar_potential(ax, wf, *, title: str | None = None):
    """Planar-averaged electrostatic potential vs z from a ``WorkFunctionResult`` (or a dict
    with the same keys): raw and macroscopic averages, E_F and the vacuum level, with the
    work function in the legend."""
    g = (lambda k: getattr(wf, k)) if not isinstance(wf, dict) else wf.__getitem__
    z = np.asarray(g("z_ang"), float)
    ax.plot(z, np.asarray(g("v_ev"), float), color="0.3", linewidth=0.8, label="planar average")
    ax.plot(z, np.asarray(g("v_macro_ev"), float), color="#1f77b4", linewidth=1.4, label="macroscopic average")
    ef = float(g("fermi_ev"))
    vac = float(g("vacuum_ev"))
    ax.axhline(ef, color="#d62728", linestyle="--", linewidth=1, label=f"E_F = {ef:.3f} eV")
    ax.axhline(vac, color="#2ca02c", linestyle=":", linewidth=1, label=f"vacuum = {vac:.3f} eV")
    ax.annotate(
        f"WF = {vac - ef:.3f} eV", xy=(float(z[len(z) // 2]), 0.5 * (ef + vac)),
        ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.6"),
    )
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("V (eV)")
    ax.set_xlim(float(z.min()), float(z.max()))
    if title:
        ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8)


def draw_arpes_map(ax, k, E, img, *, title: str | None = None, diverging: bool = False, cmap=None):
    """I(E, k) map (rows = E, columns = k) with E_F line; symmetric colour range for dichroism."""
    k = np.asarray(k, float)
    E = np.asarray(E, float)
    img = np.asarray(img, float)
    if diverging:
        vmax = float(np.nanmax(np.abs(img))) or 1.0
        kw = dict(cmap=cmap or "RdBu_r", vmin=-vmax, vmax=vmax)
    else:
        kw = dict(cmap=cmap or "inferno", vmin=0.0, vmax=float(np.nanmax(img)) or 1.0)
    im = ax.imshow(img, origin="lower", aspect="auto", extent=[k.min(), k.max(), E.min(), E.max()],
                   interpolation="nearest", **kw)
    ax.axhline(0.0, color="w" if not diverging else "k", linestyle="--", linewidth=0.8)
    ax.set_xlabel("k (1/Å)")
    ax.set_ylabel(r"E $-$ E$_F$ (eV)")
    if title:
        ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    return im

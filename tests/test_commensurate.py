"""Part 4: commensurate supercell search, stacking and rigid interlayer spacing."""
import numpy as np
from pymatgen.core import Lattice, Structure

from tensorspec.core.commensurate import (
    build_commensurate_stack,
    enumerate_supercells,
    find_commensurate_supercells,
    hnf_matrices_2d,
    layer_thickness,
    polar_2d,
    reduce_basis_2d,
    rigid_layer_centres,
)


def _wte2():
    # 1T'-WTe2 monolayer, PBE+D3 relaxed in-plane cell; 6 atoms, ~2.9 A thick
    lat = Lattice.orthorhombic(3.497941, 6.338274, 20.0)
    sp = ["W", "W", "Te", "Te", "Te", "Te"]
    fr = [[0.0, 0.0, 0.5], [0.5, 0.5, 0.5], [0.0, 0.25, 0.57], [0.5, 0.75, 0.57], [0.0, 0.75, 0.43], [0.5, 0.25, 0.43]]
    return Structure(lat, sp, fr)


def _graphene(a=2.467):
    lat = Lattice.hexagonal(a, 20.0)
    return Structure(lat, ["C", "C"], [[0, 0, 0.5], [1 / 3, 2 / 3, 0.5]])


def test_hnf_count_is_sigma():
    # number of sublattices of index n is sigma(n): 1,3,4,7,6,12 for n=1..6
    counts = {}
    for H in hnf_matrices_2d(6):
        n = int(round(np.linalg.det(H)))
        counts[n] = counts.get(n, 0) + 1
    assert [counts[n] for n in range(1, 7)] == [1, 3, 4, 7, 6, 12]


def test_reduce_basis_hexagonal():
    ab = np.array([[2.467, 0.0], [-2.467 / 2, 2.467 * np.sqrt(3) / 2]])
    M, U = reduce_basis_2d(np.array([[7, 0], [3, 6]]) @ ab)  # 7x3 rectangular graphene cell
    assert abs(np.linalg.det(U) - 1) < 1e-9 or abs(np.linalg.det(U) + 1) < 1e-9
    assert np.linalg.norm(M[0]) <= np.linalg.norm(M[1]) + 1e-9
    assert np.linalg.det(M) > 0


def test_polar_pure_strain_and_twist():
    P0 = np.diag([1.0128, 0.9889])
    th = np.radians(5.0)
    R0 = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    P, R, (s1, s2), twist = polar_2d(P0 @ R0)
    assert np.allclose(P, P0, atol=1e-9) and abs(abs(twist) - 5.0) < 1e-6
    assert abs(s1 - 1.0128) < 1e-9 and abs(s2 - 0.9889) < 1e-9


def test_identical_lattices_match_at_1x1():
    g = _graphene()
    res = find_commensurate_supercells(g, g, max_strain_pct=1.0, max_atoms=50)
    assert res and res[0].det_ref == 1 and res[0].det_over == 1 and res[0].max_strain_pct < 1e-9
    assert res[0].n_atoms == 4


def test_wte2_graphene_reference_cell():
    """Reference build: 5x2 WTe2 + 7x3 rectangular graphene, +1.28 % / -1.11 % graphene strain."""
    res = find_commensurate_supercells(_wte2(), _graphene(), max_strain_pct=1.5, max_atoms=200, max_det_ref=12, max_det_over=60)
    hits = [m for m in res if m.det_ref == 10 and m.det_over == 42]
    assert hits, [m.describe() for m in res[:5]]
    m = hits[0]
    e = sorted(m.strain_principal_pct)
    assert abs(e[1] - 1.28) < 0.05 and abs(e[0] + 1.11) < 0.05
    assert m.n_atoms == 60 + 84
    assert abs(m.cell[0] - 12.68) < 0.05 and abs(m.cell[1] - 17.49) < 0.05 and abs(m.cell[2] - 90) < 1e-6
    # strain tensor in graphene's own frame: zigzag (x) stretched, armchair compressed
    assert m.strain_tensor_pct[0, 0] > 0 and m.strain_tensor_pct[1, 1] < 0
    assert "144 atoms" in m.describe()


def test_build_commensurate_stack_geometry():
    w, g = _wte2(), _graphene()
    res = find_commensurate_supercells(w, g, max_strain_pct=1.5, max_atoms=200)
    m = [x for x in res if x.det_ref == 10 and x.det_over == 42][0]
    stack = build_commensurate_stack(w, g, m, gap_ang=3.45, vacuum_ang=20.0)
    assert len(stack) == 144
    tags = stack.site_properties["layer_tag"]
    assert tags.count("C_L2") == 84 and tags.count("W_L1") == 20
    z = stack.cart_coords[:, 2]
    z_te_top = max(z[i] for i, t in enumerate(tags) if t.startswith("Te"))
    z_c = [z[i] for i, t in enumerate(tags) if t == "C_L2"]
    assert abs(min(z_c) - z_te_top - 3.45) < 1e-6 and np.ptp(z_c) < 1e-9
    # all C-C bonds ~1.42 A (strained by about 1 %): no torn bonds after the mapping
    c_idx = [i for i, t in enumerate(tags) if t == "C_L2"]
    sub = Structure(stack.lattice, ["C"] * len(c_idx), stack.cart_coords[c_idx], coords_are_cartesian=True)
    d = sub.distance_matrix + np.eye(len(sub)) * 10
    nn = np.sort(d, axis=1)[:, :3]
    assert nn.min() > 1.38 and nn.max() < 1.47
    # vacuum + slab thickness = c
    assert abs(stack.lattice.c - (np.ptp(z) + 20.0)) < 1e-6
    assert abs(stack.lattice.a - m.cell[0]) < 1e-6


def test_rigid_layer_centres():
    assert rigid_layer_centres([2.9, 0.0, 2.9], 3.4, mode="face") == [0.0, 0.0 + 1.45 + 3.4, 1.45 + 3.4 + 1.45 + 3.4]
    assert rigid_layer_centres([2.9, 2.9], 6.5, mode="centre", z0=1.0) == [1.0, 7.5]
    assert abs(layer_thickness(_wte2()) - 0.14 * 20.0) < 1e-9

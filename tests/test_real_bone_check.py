"""A13 voxels, placement and decision rule."""

import numpy as np
import pytest

from src.data import real_bone_check as rb


def cube(side=0.02):
    v = np.array([[x, y, z] for x in (0, side) for y in (0, side) for z in (0, side)], float)
    f = np.array(
        [
            [0, 2, 1],
            [1, 2, 3],
            [4, 5, 6],
            [5, 7, 6],
            [0, 1, 4],
            [1, 5, 4],
            [2, 6, 3],
            [3, 6, 7],
            [0, 4, 2],
            [2, 4, 6],
            [1, 3, 5],
            [3, 7, 5],
        ]
    )
    return v + 0.0003, f


def test_voxelise_a_cube():
    v, f = cube()
    mask, _ = rb.voxelise(v, f)
    assert mask.sum() * rb.DL**3 == pytest.approx(rb.mesh_volume(v, f), rel=0.05)


def test_boxes_cover_the_mask_exactly():
    m = np.zeros((6, 4, 3), bool)
    m[1:4, 1, 1] = True
    m[0, 2, 2] = m[5, 2, 2] = True
    vol = sum(np.prod(np.subtract(b, a)) for a, b in rb.boxes(m))
    assert vol == pytest.approx(m.sum() * rb.DL**3)


def test_decide():
    rows = [{"source": "gssi1500", "base_over_top": x} for x in [1.2] * 6 + [0.9] * 2]
    rows += [{"source": "dipole1500", "base_over_top": 1.1}]
    assert rb.decide(rows)["B1"]["reading"] == "partial"
    rows[6]["base_over_top"] = 1.5
    assert rb.decide(rows)["B1"]["reading"] == "holds"

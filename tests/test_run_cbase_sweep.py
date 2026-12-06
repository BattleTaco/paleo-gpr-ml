"""The Cbase diffraction stack must focus a hyperbola at its apex, not on a stronger limb."""

from __future__ import annotations

import numpy as np

from src.models.run_cbase_sweep import DECIMATE, detect, hyperbola_rows


def test_stack_finds_apex_even_when_limbs_are_brighter():
    dt, freq, v, step = 4.7e-12, 800.0, 0.15, 0.004
    n_t, n_x, x0 = 2500, 96, 40
    delay = np.sqrt(2) / (freq * 1e6)
    dtr = dt * 1e9
    t0 = (2 * 0.09 / v + delay * 1e9) / dtr  # apex rows
    rows = hyperbola_rows(np.array([t0]), (np.arange(n_x) - x0) * step, v * dtr, delay * 1e9 / dtr)[
        0
    ]
    env = np.zeros((n_t, n_x))
    for j, rr in enumerate(rows):
        i = int(round(rr))
        if i < n_t:
            # amplitude grows away from the apex, like the limb lobes seen in the A1 B-scans
            env[max(i - 20, 0) : i + 20, j] = 1.0 + 0.02 * abs(j - x0)
    (ai, aj), (r0, r1, c0, c1), score = detect(env, dt, freq, v, step, t_min_s=delay)
    assert abs(aj - x0) <= 2
    assert abs(ai - t0) <= 3 * DECIMATE + 20
    assert c0 <= x0 < c1 and r0 <= t0 < r1 and score > 0

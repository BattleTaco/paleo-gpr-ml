"""Tests for the controlled gprMax generator.

The critical invariant for the experiment is that the four target types in a scene differ
in nothing but the target dielectric, which is what makes H1b causal. I test that here,
plus the anti-bone polarity-matching physics and the structural validity of the .in files.
"""

from __future__ import annotations

import pytest

from src.data.forward_model_1d import reflection_coefficient
from src.data.generate_gprmax_models import (
    TARGET_TYPES,
    Scene,
    _geometry,
    build_input_file,
    build_scenes,
    eps_for_reflection,
    generate,
    matched_low_eps_target,
    sweep_label,
)

CONFIG = {
    "experiment": {"name": "test", "seed": 42},
    "domain": {"air_gap_m": 0.04, "ground_depth_m": 0.30, "width_m": 0.50, "dx_m": 0.002},
    "antenna": {"separation_m": 0.04, "trace_step_m": 0.004, "time_window_ns": 12.0},
    "target": {
        "bone_eps": 9.0,
        "void_eps": 1.0,
        "radius_m": 0.05,
        "host_sigma_s_m": 0.005,
        "target_sigma_s_m": 0.0,
    },
    "grid": {
        "hosts": {"dry_sand": 4.0, "limestone": 6.0},
        "depths_m": [0.10, 0.20],
        "freqs_mhz": [400, 800],
        "x_center_m": 0.25,
    },
}


def test_anti_bone_matches_bone_magnitude_opposite_sign():
    host, bone = 4.0, 9.0
    eps_anti = matched_low_eps_target(host, bone)
    r_bone = reflection_coefficient(host, bone)
    r_anti = reflection_coefficient(host, eps_anti)
    # Same magnitude, opposite sign (this IS the causal control).
    assert abs(r_anti) == pytest.approx(abs(r_bone), abs=1e-6)
    assert r_bone < 0 < r_anti
    # And it must be a genuine low-eps target (below host).
    assert eps_anti < host


def test_anti_bone_specific_value_dry_sand():
    # Documented worked example: host eps 4, bone eps 9 -> anti-bone eps ~1.78.
    assert matched_low_eps_target(4.0, 9.0) == pytest.approx(1.778, abs=1e-3)


def test_null_target_equals_host():
    scenes = build_scenes(CONFIG)
    for s in scenes:
        if s.target_type == "null":
            assert s.eps_target == pytest.approx(s.host_eps)


def test_void_and_bone_eps():
    scenes = build_scenes(CONFIG)
    voids = [s for s in scenes if s.target_type == "void"]
    bones = [s for s in scenes if s.target_type == "bone"]
    assert all(s.eps_target == 1.0 for s in voids)
    assert all(s.eps_target == 9.0 for s in bones)


def test_four_target_types_per_scene_share_geometry():
    """The control invariant: within a scene_id, only eps_target varies."""
    scenes = build_scenes(CONFIG)
    by_scene: dict[str, list[Scene]] = {}
    for s in scenes:
        by_scene.setdefault(s.scene_id, []).append(s)

    for scene_id, group in by_scene.items():
        assert {s.target_type for s in group} == set(TARGET_TYPES), scene_id
        # Everything except target_type and eps_target must be identical across the group.
        for field in ("host_eps", "depth_m", "radius_m", "freq_mhz", "x_center_m"):
            values = {getattr(s, field) for s in group}
            assert len(values) == 1, f"{field} varied within scene {scene_id}: {values}"


def test_grid_size():
    # 2 hosts x 2 depths x 2 freqs x 4 target types
    assert len(build_scenes(CONFIG)) == 2 * 2 * 2 * 4


def test_geometry_target_depth_and_traces():
    scene = build_scenes(CONFIG)[0]
    geo = _geometry(scene, CONFIG)
    # Target sits 'depth' below the surface.
    assert geo.target_y == pytest.approx(geo.surface_y - scene.depth_m)
    assert geo.surface_y == pytest.approx(CONFIG["domain"]["ground_depth_m"])
    # Antenna pair stays inside the domain.
    last_rx = geo.rx_x + (geo.n_traces - 1) * geo.trace_step
    assert last_rx <= geo.domain_x
    assert geo.n_traces > 1


def test_input_file_has_required_directives():
    scene = build_scenes(CONFIG)[0]
    geo = _geometry(scene, CONFIG)
    text = build_input_file(scene, geo, CONFIG)
    for directive in (
        "#domain:",
        "#dx_dy_dz:",
        "#time_window:",
        "#material:",
        "#waveform: ricker",
        "#hertzian_dipole:",
        "#rx:",
        "#src_steps:",
        "#cylinder:",
        "#box:",
    ):
        assert directive in text, f"missing {directive}"
    # The target permittivity must actually appear in a material line.
    assert f"{scene.eps_target:.4g}" in text


def test_generate_writes_files_and_manifest(tmp_path):
    manifest = generate(CONFIG, tmp_path)
    assert manifest.exists()
    in_files = list(tmp_path.glob("*.in"))
    assert len(in_files) == len(build_scenes(CONFIG))
    # Manifest has one data row per .in file.
    rows = manifest.read_text().strip().splitlines()
    assert len(rows) - 1 == len(in_files)


# --- Amendment A1: host-relative r sweep ---------------------------------------------------

SWEEP = [0.30, 0.20, 0.10, 0.05, 0.0, -0.05, -0.10, -0.20, -0.30]
SWEEP_CONFIG = {
    **CONFIG,
    "target": {**CONFIG["target"], "sweep_r": SWEEP},
    "grid": {**CONFIG["grid"], "hosts": {"dry_sand": 4.0, "limestone": 8.4}},
}


@pytest.mark.parametrize("host", [4.0, 8.4])
@pytest.mark.parametrize("r", SWEEP)
def test_eps_for_reflection_inverts_reflection_coefficient(host, r):
    assert reflection_coefficient(host, eps_for_reflection(host, r)) == pytest.approx(r, abs=1e-9)


def test_eps_for_reflection_matches_a1_table():
    # experiment_03 section 3.2: mineralized bone (r = -0.20) is 9.00 in sand, 18.90 in limestone.
    assert eps_for_reflection(4.0, -0.20) == pytest.approx(9.0, abs=1e-9)
    assert eps_for_reflection(8.4, -0.20) == pytest.approx(18.9, abs=1e-9)
    assert eps_for_reflection(8.4, 0.20) == pytest.approx(3.7333, abs=1e-4)
    # The old anti_bone in sand is exactly the r = +0.20 point.
    assert eps_for_reflection(4.0, 0.20) == pytest.approx(matched_low_eps_target(4.0, 9.0))


def test_eps_for_reflection_rejects_out_of_range():
    with pytest.raises(ValueError):
        eps_for_reflection(4.0, 1.0)


def test_sweep_labels():
    assert sweep_label(0.0) == "null"
    assert sweep_label(0.20) == "rp020"
    assert sweep_label(-0.05) == "rm005"
    with pytest.raises(ValueError):
        sweep_label(0.125)


def test_sweep_grid_and_pairing():
    scenes = build_scenes(SWEEP_CONFIG)
    # 2 hosts x 2 depths x 2 freqs x (void + 9 r values)
    assert len(scenes) == 2 * 2 * 2 * 10
    by_scene: dict[str, list[Scene]] = {}
    for s in scenes:
        by_scene.setdefault(s.scene_id, []).append(s)
    for scene_id, group in by_scene.items():
        assert len({s.target_type for s in group}) == 10, scene_id
        for field in ("host_eps", "depth_m", "radius_m", "freq_mhz", "x_center_m"):
            assert len({getattr(s, field) for s in group}) == 1, (scene_id, field)
        for s in group:
            if s.target_type == "void":
                assert s.eps_target == 1.0
            else:
                # r is relative to this host, so the stored r_target is the swept value.
                assert s.r_target == pytest.approx(
                    {sweep_label(r): r for r in SWEEP}[s.target_type], abs=1e-3
                )
            if s.target_type == "null":
                assert s.eps_target == pytest.approx(s.host_eps)


def test_sweep_mirror_pairs_share_abs_r():
    scenes = [s for s in build_scenes(SWEEP_CONFIG) if s.scene_id.startswith("limestone_d010")]
    scenes = [s for s in scenes if s.freq_mhz == 400]
    r = {s.target_type: s.r_target for s in scenes}
    for k in ("005", "010", "020", "030"):
        assert r[f"rp{k}"] == pytest.approx(-r[f"rm{k}"], abs=1e-3)
        assert r[f"rp{k}"] > 0


def test_sweep_rejects_duplicates():
    cfg = {**SWEEP_CONFIG, "target": {**SWEEP_CONFIG["target"], "sweep_r": [0.2, 0.2]}}
    with pytest.raises(ValueError):
        build_scenes(cfg)


def test_full_a1_layout_matches_spec():
    """configs/synthetic_a1_full.yaml: 40 cells per host (32 at 800 MHz, 8 at 400), 10 values."""
    from pathlib import Path

    import yaml

    from src.data.generate_gprmax_models import layout_cells

    cfg = yaml.safe_load(Path("configs/synthetic_a1_full.yaml").read_text())
    cells = layout_cells(cfg["grid"])
    assert len(cells) == 40
    assert sum(c["freq"] == 800 for c in cells) == 32
    scenes = build_scenes(cfg)
    assert len(scenes) == 2 * 40 * 10
    ids = {s.scene_id for s in scenes}
    assert len(ids) == 80
    for sid in ids:  # every cell has void plus the 9 sweep points, nothing else varies
        group = [s for s in scenes if s.scene_id == sid]
        assert len(group) == 10
        for f in ("host_eps", "depth_m", "radius_m", "freq_mhz", "x_center_m"):
            assert len({getattr(s, f) for s in group}) == 1


def test_layout_rejects_duplicates_and_out_of_ground():
    from src.data.generate_gprmax_models import layout_cells

    block = {"freqs_mhz": [800], "depths_m": [0.1], "radii_m": [0.05], "x_centers_m": [0.25]}
    with pytest.raises(ValueError):
        layout_cells({"layout": [block, block]})
    cfg = {
        **CONFIG,
        "grid": {"hosts": {"dry_sand": 4.0}, "layout": [{**block, "depths_m": [0.27]}]},
    }
    with pytest.raises(ValueError):
        build_scenes(cfg)

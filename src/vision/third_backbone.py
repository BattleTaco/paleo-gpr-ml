"""Experiment 13: a third backbone family. Do the museum verdicts hold for a supervised CNN?

    python -m src.vision.third_backbone check   --pilot P --genus G   # code checks 1 and 2
    python -m src.vision.third_backbone embed   --pilot P --genus G   # ConvNeXt, every input
    python -m src.vision.third_backbone analyse --pilot P --genus G   # T0, T1

Definitions are experiment 13. The backbone is timm's ConvNeXt-Large (ImageNet-22k, fine-tuned on
1k) at a pinned revision, pooled pre-logits, L2-normalised. It writes one more embedding file next
to each existing DINOv2 and SigLIP 2 file, in the same format, and then calls each experiment's own
analysis unchanged. Nothing here edits an earlier result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.vision.annotate_consensus import read_csv

NAME = "convnext"
MODEL_ID, REVISION = "timm/convnext_large.fb_in22k_ft_in1k", "dc2e53f"
DIM = 1536
# experiment 13 section 3: the eight verdicts T1 is about, and the ones only reported
T1_VERDICTS = ["04 P1", "04 P2", "07 M1", "07 M3", "10 M1", "10 M2", "10b O2", "11 S1"]
REPORTED = ["07 M2", "10b O1", "10b O3"]
EARLIER = ["dinov2", "siglip2"]
OPPOSITE = {("supported", "refuted"), ("refuted", "supported")}


# ---------------------------------------------------------------- embedding


def load_model():
    import timm
    import torch

    model = timm.create_model(f"hf-hub:{MODEL_ID}@{REVISION}", pretrained=True, num_classes=0)
    model = model.to("cuda").eval()
    cfg = timm.data.resolve_model_data_config(model)
    tf = timm.data.create_transform(**cfg, is_training=False)
    torch.backends.cudnn.benchmark = True
    return model, tf


def embed(paths: list[Path], model, tf, bs: int = 64) -> np.ndarray:
    import torch
    from PIL import Image

    out = []
    with torch.inference_mode():
        for i in range(0, len(paths), bs):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i : i + bs]])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = model(x.to("cuda"))
            out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def full_inputs(data: Path) -> tuple[dict, list[Path]]:
    """The full-photo probe set, read from the DINOv2 file so the order is the same."""
    z = np.load(data / "_emb" / "dinov2_full_probe.npz", allow_pickle=False)
    meta = {k: z[k] for k in ("files", "labels", "institutions", "groups")}
    return meta, [data / str(f) for f in meta["files"]]


def view_inputs(folder: Path, views: list[str]) -> tuple[list[str], dict]:
    ids = [r["id"] for r in read_csv(folder / "files.csv")]
    return ids, {v: [folder / v / f"{i}.jpg" for i in ids] for v in views}


def cmd_embed(pilot: Path, genus: Path) -> None:
    from src.vision.cutout_probe import VIEWS as C_VIEWS
    from src.vision.cutout_probe import cdir
    from src.vision.outline_probe import VIEWS as O_VIEWS
    from src.vision.outline_probe import odir

    model, tf = load_model()
    for data in (pilot, genus):
        meta, paths = full_inputs(data)
        x = embed(paths, model, tf)
        np.savez(data / "_emb" / f"{NAME}_full_probe.npz", x=x, **meta)
        print(f"  {data.name} full: {x.shape}", flush=True)
    for folder, views in ((cdir(genus), C_VIEWS), (odir(genus), O_VIEWS)):
        ids, paths = view_inputs(folder, views)
        out = {v: embed(p, model, tf) for v, p in paths.items()}
        np.savez(folder / f"emb_{NAME}.npz", ids=np.array(ids), **out)
        print(f"  {folder.name}: " + " ".join(f"{v} {a.shape}" for v, a in out.items()), flush=True)


def check_file(path: Path, ref: Path, keys: list[str]) -> str:
    """Code check 2: same order as the DINOv2 file, finite, unit length, DIM columns."""
    z, r = np.load(path, allow_pickle=False), np.load(ref, allow_pickle=False)
    order = "files" if "files" in r else "ids"
    assert list(z[order]) == list(r[order]), f"{path.name}: order differs from {ref.name}"
    for k in keys:
        a = z[k]
        assert a.shape == (len(r[order]), DIM), f"{path.name} {k}: shape {a.shape}"
        assert np.isfinite(a).all(), f"{path.name} {k}: not finite"
        assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-3), f"{path.name} {k}: norm"
    return f"{path.name}: {len(r[order])} rows, {keys} ok"


def cmd_check(pilot: Path, genus: Path) -> None:
    from src.vision.cutout_probe import VIEWS as C_VIEWS
    from src.vision.cutout_probe import cdir
    from src.vision.outline_probe import VIEWS as O_VIEWS
    from src.vision.outline_probe import odir

    files = [
        (
            pilot / "_emb" / f"{NAME}_full_probe.npz",
            pilot / "_emb" / "dinov2_full_probe.npz",
            ["x"],
        ),
        (
            genus / "_emb" / f"{NAME}_full_probe.npz",
            genus / "_emb" / "dinov2_full_probe.npz",
            ["x"],
        ),
        (cdir(genus) / f"emb_{NAME}.npz", cdir(genus) / "emb_dinov2.npz", C_VIEWS),
        (odir(genus) / f"emb_{NAME}.npz", odir(genus) / "emb_dinov2.npz", O_VIEWS),
    ]
    if not all(f.exists() for f, _, _ in files):  # check 1 only: before the real run
        model, tf = load_model()
        _, paths = full_inputs(genus)
        a, b = embed(paths[:32], model, tf), embed(paths[:32], model, tf)
        d = float(np.abs(a - b).max())
        assert d < 1e-2, f"repeat embedding differs by {d}"
        print(f"check 1: 32 photos embedded twice, max abs difference {d:.2e}")
        return
    for f, ref, keys in files:
        print("check 2: " + check_file(f, ref, keys))


# ---------------------------------------------------------------- analysis


def run_all(pilot: Path, genus: Path, out_dir: Path) -> dict:
    """Each experiment's own analysis on the ConvNeXt file. Returns {'04 P1': verdict, ...}
    plus the numbers, and writes one json per experiment."""
    import src.vision.cutout_probe as cp
    import src.vision.genus_probe as gp
    import src.vision.outline_probe as op
    import src.vision.shortcut_probe as sp
    import src.vision.species_probe as spp

    out: dict = {"verdicts": {}, "numbers": {}}
    v, n = out["verdicts"], out["numbers"]

    r = sp.run_backbone(pilot, NAME, out_dir / "04")
    v["04 P1"], v["04 P2"] = r["P1"]["verdict"], r["P2"]["verdict"]
    n["04 G"] = [r["P2"]["G"], *r["P2"]["ci"]]

    r = gp.analyse(*gp.load(genus, NAME))
    _dump(out_dir / "07", r)
    for k in ("M1", "M2", "M3"):
        v[f"07 {k}"] = r[k]["verdict"]

    gen, cls, inst, groups, files = cp.pool_rows(genus)
    assert [x["file"] for x in read_csv(cp.cdir(genus) / "files.csv")] == list(files)
    r = cp.analyse_views(cp.load_xs(genus, NAME, cp.VIEWS), gen, cls, inst, groups)
    _dump(out_dir / "10", r)
    out["T0"] = bool(r["genus"]["passes"])
    n["10 Q_C"] = r["genus"]["Q_C"]
    for k in ("M1", "M2"):
        v[f"10 {k}"] = r[k]["verdict"] if out["T0"] else "not decided"
        n[f"10 R_{'C' if k == 'M1' else 'B'}"] = [r[k]["value"], *r[k]["ci"]]

    gen, _, inst, groups, files = op.pool_rows(genus)
    rows = read_csv(op.odir(genus) / "files.csv")
    assert [x["file"] for x in rows] == list(files)
    g0 = float(np.median([float(x["iou_G"]) for x in rows])) >= op.G0_MIN
    r = op.shares(op.load_xs(genus, NAME, op.VIEWS), gen, inst, groups)
    r["verdicts"] = op.decide(r, g0)
    _dump(out_dir / "10b", r)
    for k in ("O1", "O2", "O3"):
        v[f"10b {k}"] = r["verdicts"][k]

    r = spp.analyse(*spp.load(genus, NAME))
    _dump(out_dir / "11", r)
    v["11 S1"] = r.get("verdict", "not decided") if r["S0"] else "not decided"
    return out


def _dump(d: Path, r: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{NAME}.json").write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")


def earlier_verdicts(results: Path) -> dict[str, dict[str, str]]:
    """What DINOv2 and SigLIP 2 got, read from the original result files."""
    out: dict[str, dict[str, str]] = {}
    for b in EARLIER:
        e04 = json.loads((results / "experiment_04" / f"{b}.json").read_text(encoding="utf-8"))
        e07 = json.loads((results / "experiment_07" / f"{b}.json").read_text(encoding="utf-8"))
        e10 = json.loads((results / "experiment_10" / f"{b}.json").read_text(encoding="utf-8"))
        e10b = json.loads((results / "experiment_10b" / "result.json").read_text(encoding="utf-8"))
        e11 = json.loads((results / "experiment_11" / "result.json").read_text(encoding="utf-8"))
        out[b] = {
            "04 P1": e04["P1"]["verdict"],
            "04 P2": e04["P2"]["verdict"],
            **{f"07 {k}": e07[k]["verdict"] for k in ("M1", "M2", "M3")},
            **{f"10 {k}": e10[k]["verdict"] for k in ("M1", "M2")},
            **{f"10b {k}": e10b[b]["verdicts"][k] for k in ("O1", "O2", "O3")},
            "11 S1": e11[b]["verdict"],
        }
    return out


def decide_t1(new: dict[str, str], earlier: dict[str, dict[str, str]], t0: bool) -> dict:
    """T1: same verdict as both earlier backbones on all eight; refuted if any goes the
    opposite way; otherwise inconclusive. Without T0, the two cutout verdicts are left out."""
    keys = [k for k in T1_VERDICTS if t0 or not k.startswith("10 ")]
    rows = {k: {"new": new[k], **{b: earlier[b][k] for b in EARLIER}} for k in keys}
    flips = [k for k, r in rows.items() if any((r[b], r["new"]) in OPPOSITE for b in EARLIER)]
    same = [k for k, r in rows.items() if all(r[b] == r["new"] for b in EARLIER)]
    verdict = "refuted" if flips else ("supported" if len(same) == len(keys) else "inconclusive")
    return {
        "verdict": verdict,
        "judged_on": keys,
        "flips": flips,
        "not_matching": [k for k in keys if k not in same],
        "rows": rows,
    }


def cmd_analyse(pilot: Path, genus: Path, out_dir: Path) -> None:
    res = run_all(pilot, genus, out_dir)
    earlier = earlier_verdicts(Path("results"))
    res["T1"] = decide_t1(res["verdicts"], earlier, res["T0"])
    res["reported"] = {
        k: {"new": res["verdicts"][k], **{b: earlier[b][k] for b in EARLIER}} for k in REPORTED
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(f"T0 (ConvNeXt cutouts keep the genus) -> {'pass' if res['T0'] else 'FAIL'}")
    for k, r in {**res["T1"]["rows"], **res["reported"]}.items():
        print(f"  {k:7s} convnext {r['new']:13s} dinov2 {r['dinov2']:13s} siglip2 {r['siglip2']}")
    for k, val in res["numbers"].items():
        print(
            f"  {k}: "
            + (
                f"{val:.3f}"
                if isinstance(val, float)
                else f"{val[0]:.3f} [{val[1]:.3f}, {val[2]:.3f}]"
            )
        )
    print(
        f"T1 -> {res['T1']['verdict']}"
        + (f" (flips: {res['T1']['flips']})" if res["T1"]["flips"] else "")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["check", "embed", "analyse"])
    ap.add_argument("--pilot", required=True, type=Path)
    ap.add_argument("--genus", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("results/experiment_13"))
    a = ap.parse_args()
    if a.command == "check":
        cmd_check(a.pilot, a.genus)
    elif a.command == "embed":
        cmd_embed(a.pilot, a.genus)
    else:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        cmd_analyse(a.pilot, a.genus, a.out_dir)


if __name__ == "__main__":
    main()

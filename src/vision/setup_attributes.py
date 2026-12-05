"""Experiment 08: blind setup-attribute labels for the experiment 07 analysis set.

    python -m src.vision.setup_attributes blind     --data-dir D   # anonymised copies + key
    python -m src.vision.setup_attributes qwen      --data-dir D   # annotator A
    python -m src.vision.setup_attributes clipens   --data-dir D   # annotator B
    python -m src.vision.setup_attributes refsample --data-dir D   # 200 ids for the reference
    (reference: Claude Sonnet, blind, two independent passes written to
    _setup/blind/ref/pass1.csv and pass2.csv: id + one column per attribute, same definitions)
    python -m src.vision.setup_attributes refmerge  --data-dir D   # ids for pass 3, or merge
    python -m src.vision.setup_attributes gate      --data-dir D   # G0, consensus, freeze
    Experiment 08b (annotator B replaced by Pixtral-12B, everything else frozen):
    python -m src.vision.setup_attributes pixtral   --data-dir D [--ids a,b,c]
    python -m src.vision.setup_attributes gate      --data-dir D --b pixtral

Definitions and decision rules are experiment 08 sections 1 and 3. Annotators read only
_setup/blind/<id>.jpg (random ids, longest side 768 px). The id -> file key is
_setup/blind_key.csv, which no annotator reads.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.vision.annotate_consensus import (
    PROBE_MODELS,
    QWEN_ID,
    QWEN_REV,
    kappa,
    load_probe_model,
    read_csv,
    write_csv,
)

ATTRS = {
    "background": ["light", "dark", "coloured", "natural"],
    "scale": ["yes", "no"],
    "colour_chart": ["yes", "no"],
    "label": ["yes", "no"],
    "fill": ["large", "small"],
    "views": ["one", "several"],
}
UNKNOWN = "unknown"
KAPPA_MIN, REF_MIN, MIN_ATTRS = 0.60, 0.85, 3
REF_N, REF_SEED, BLIND_SEED = 200, 8, 1234
PIXTRAL_ID, PIXTRAL_REV = "mistral-community/pixtral-12b", "c2756cb"  # experiment 08b, B'
TAGS = {"clipens": "", "pixtral": "_08b"}  # gate output suffix per second annotator
ENSEMBLE = ["pe", "siglip"]  # no SigLIP 2: it is one of the probed backbones

# The same text goes to Qwen and to the reference annotator, word for word.
DEFINITIONS = """You are describing how a museum photo of a fossil was taken. For each attribute
pick exactly one value.
- background: light (white, cream, light grey); dark (black, dark grey); coloured (blue, green or
  another clearly saturated colour); natural (wood, cloth, rock, tray, foam or any textured
  surface).
- scale: yes (a ruler, scale bar or scale cube is in the photo); no.
- colour_chart: yes (a colour or grey card is in the photo); no.
- label: yes (a paper label, tag or card is in the photo; numbers written on the fossil itself
  don't count); no.
- fill: large (the fossil fills about a quarter of the frame or more); small.
- views: one (one fossil, one view); several (more than one fossil, or the same fossil shown more
  than once)."""

PROMPTS = {
    "background": {
        "light": ["a fossil photographed on a white background",
                  "a fossil on a plain light grey background"],
        "dark": ["a fossil photographed on a black background",
                 "a fossil on a plain dark background"],
        "coloured": ["a fossil photographed on a blue background",
                     "a fossil on a green background", "a fossil on a brightly coloured backdrop"],
        "natural": ["a fossil lying on a wooden table", "a fossil in a specimen tray",
                    "a fossil on cloth or foam", "a fossil still in its rock matrix"]},
    "scale": {"yes": ["a fossil next to a ruler", "a fossil photo with a scale bar",
                      "a fossil with a scale cube"],
              "no": ["a fossil photo without any ruler or scale bar"]},
    "colour_chart": {"yes": ["a fossil photo with a colour checker card",
                             "a fossil next to a grey card and colour patches"],
                     "no": ["a fossil photo without any colour card"]},
    "label": {"yes": ["a fossil next to a paper museum label", "a fossil with a handwritten tag"],
              "no": ["a fossil photo with no paper label or tag"]},
    "fill": {"large": ["a close-up photo where the fossil fills the frame"],
             "small": ["a small fossil in the middle of a large empty background"]},
    "views": {"one": ["a single fossil shown once"],
              "several": ["several fossils in one photo",
                          "the same fossil shown from two sides in one photo"]},
}


def sdir(data: Path) -> Path:
    return data / "_setup"


def bdir(data: Path) -> Path:
    return sdir(data) / "blind"


def analysis_files(data: Path) -> list[str]:
    """Files of the experiment 07 analysis set, in probe order."""
    from src.vision.genus_probe import eligible

    z = np.load(data / "_emb" / "dinov2_full_probe.npz", allow_pickle=False)
    gen = {r["file"]: f"{r['label']}|{r['cell_genus']}" for r in read_csv(data / "manifest.csv")}
    g = np.array([gen[f] for f in z["files"]])
    keep = eligible(g, z["institutions"], z["groups"])
    return [str(f) for f in z["files"][keep]]


def cmd_blind(data: Path) -> None:
    out = bdir(data)
    if out.exists() and any(out.glob("annot_*.csv")):
        raise SystemExit(f"{out} already has annotations")
    files = analysis_files(data)
    order = list(range(len(files)))
    random.Random(BLIND_SEED).shuffle(order)
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for k, i in enumerate(order):
        pid = f"s{k:04d}"
        img = Image.open(data / files[i]).convert("RGB")
        img.thumbnail((768, 768))
        img.save(out / f"{pid}.jpg", quality=90)
        key.append([pid, files[i]])
    write_csv(sdir(data) / "blind_key.csv", ["id", "file"], key)
    print(f"{len(key)} anonymised photos in {out}")


def ids(data: Path) -> list[str]:
    return [r["id"] for r in read_csv(sdir(data) / "blind_key.csv")]


def parse_attrs(text: str) -> dict[str, str]:
    """Attribute values from a model answer; anything missing or off-list is unknown."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    d = {str(k).strip().lower(): str(v).strip().lower() for k, v in d.items()}
    return {a: (d.get(a) if d.get(a) in vals else UNKNOWN) for a, vals in ATTRS.items()}


@torch.inference_mode()
def cmd_qwen(data: Path) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(QWEN_ID, revision=QWEN_REV)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_ID, revision=QWEN_REV, dtype=torch.bfloat16).to("cuda").eval()
    ask = (DEFINITIONS + "\n\nAnswer with JSON only, one key per attribute: "
           + json.dumps({a: "|".join(v) for a, v in ATTRS.items()}))
    rows = []
    for k, pid in enumerate(ids(data)):
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": str(bdir(data) / f"{pid}.jpg")},
            {"type": "text", "text": ask}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=120, do_sample=False)
        text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        a = parse_attrs(text)
        rows.append([pid, *[a[x] for x in ATTRS], text.strip().replace("\n", " ")[:200]])
        if (k + 1) % 250 == 0:
            print(f"  qwen {k + 1}", flush=True)
    write_csv(bdir(data) / "annot_qwen.csv", ["id", *ATTRS, "raw"], rows)
    for i, a in enumerate(ATTRS):
        print(f"  {a}: {dict(Counter(r[1 + i] for r in rows))}")


@torch.inference_mode()
def cmd_pixtral(data: Path, only: list[str] | None = None) -> None:
    """Experiment 08b annotator B': same prompt and parsing as Qwen. With `only`, a parse check
    on those ids, written to annot_pixtral_check.csv."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(PIXTRAL_ID, revision=PIXTRAL_REV)
    model = AutoModelForImageTextToText.from_pretrained(
        PIXTRAL_ID, revision=PIXTRAL_REV, dtype=torch.bfloat16).to("cuda").eval()
    ask = (DEFINITIONS + "\n\nAnswer with JSON only, one key per attribute: "
           + json.dumps({a: "|".join(v) for a, v in ATTRS.items()}))
    rows = []
    for k, pid in enumerate(only or ids(data)):
        img = Image.open(bdir(data) / f"{pid}.jpg").convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img}, {"type": "text", "text": ask}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        out = model.generate(**inp, max_new_tokens=120, do_sample=False)
        text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        a = parse_attrs(text)
        rows.append([pid, *[a[x] for x in ATTRS], text.strip().replace("\n", " ")[:200]])
        if (k + 1) % 250 == 0:
            print(f"  pixtral {k + 1}", flush=True)
    name = "annot_pixtral_check.csv" if only else "annot_pixtral.csv"
    write_csv(bdir(data) / name, ["id", *ATTRS, "raw"], rows)
    for i, a in enumerate(ATTRS):
        print(f"  {a}: {dict(Counter(r[1 + i] for r in rows))}")


@torch.inference_mode()
def cmd_clipens(data: Path) -> None:
    pids = ids(data)
    paths = [bdir(data) / f"{p}.jpg" for p in pids]
    norm = torch.nn.functional.normalize
    probs: dict[str, np.ndarray] = {}
    for name in ENSEMBLE:
        text_vecs, image_vecs, scale = load_probe_model(name)
        ims = torch.cat([norm(image_vecs(paths[i:i + 32]), dim=-1)
                         for i in range(0, len(paths), 32)])
        for a, vals in ATTRS.items():
            t = torch.stack([norm(norm(text_vecs(PROMPTS[a][v]), dim=-1).mean(0), dim=-1)
                             for v in vals])
            p = torch.softmax(scale * ims @ t.T, dim=-1).cpu().numpy()
            probs[a] = probs.get(a, 0) + p / len(ENSEMBLE)
        del text_vecs, image_vecs, ims
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  {name} done", flush=True)
    rows = [[pid, *[ATTRS[a][int(probs[a][i].argmax())] for a in ATTRS]]
            for i, pid in enumerate(pids)]
    write_csv(bdir(data) / "annot_clipens.csv", ["id", *ATTRS], rows)
    for i, a in enumerate(ATTRS):
        print(f"  {a}: {dict(Counter(r[1 + i] for r in rows))}")


def cmd_refsample(data: Path) -> None:
    """200 ids stratified by museum (proportional, at least 10 each), seed 8."""
    key = read_csv(sdir(data) / "blind_key.csv")
    inst = {r["file"]: r["institution"] for r in read_csv(data / "manifest.csv")}
    by: dict[str, list[str]] = {}
    for r in key:
        by.setdefault(inst[r["file"]], []).append(r["id"])
    rng = random.Random(REF_SEED)
    n = {m: max(10, round(REF_N * len(v) / len(key))) for m, v in by.items()}
    while sum(n.values()) > REF_N:
        n[max(n, key=n.get)] -= 1
    pick = sorted(p for m, v in sorted(by.items()) for p in rng.sample(sorted(v), n[m]))
    write_csv(sdir(data) / "reference_ids.csv", ["id"], [[p] for p in pick])
    print(f"{len(pick)} reference ids: {n}")


def consensus(a: list[str], b: list[str]) -> list[str]:
    return [x if x == y and x != UNKNOWN else UNKNOWN for x, y in zip(a, b)]


def gate(qwen: dict, clip: dict, ref: dict) -> dict:
    """G0 per attribute. qwen/clip: {id: {attr: value}} over all ids; ref over the sample."""
    pids = sorted(qwen)
    out = {}
    for a in ATTRS:
        qa, ca = [qwen[p][a] for p in pids], [clip[p][a] for p in pids]
        k = kappa(qa, ca)
        cons = dict(zip(pids, consensus(qa, ca)))
        rs = [p for p in ref if cons[p] != UNKNOWN and ref[p][a] != UNKNOWN]
        agree = sum(cons[p] == ref[p][a] for p in rs) / len(rs) if rs else 0.0
        out[a] = {"kappa": k, "ref_agree": agree, "ref_n": len(rs),
                  "consensus_share": sum(v != UNKNOWN for v in cons.values()) / len(pids),
                  "passes": bool(k >= KAPPA_MIN and agree >= REF_MIN)}
    return out


def majority(p1: dict, p2: dict, p3: dict) -> dict:
    """Reference value per id and attribute: passes 1 and 2 if they agree, else the value pass 3
    shares with one of them, else unknown. p3 holds only the ids that needed it."""
    out = {}
    for pid in p1:
        row = {}
        for a in ATTRS:
            x, y = p1[pid][a], p2[pid][a]
            if x == y:
                row[a] = x
            else:
                z = p3.get(pid, {}).get(a, UNKNOWN)
                row[a] = z if z in (x, y) and z != UNKNOWN else UNKNOWN
        out[pid] = row
    return out


def cmd_refmerge(data: Path) -> None:
    """Without pass3.csv: write the ids where passes 1 and 2 differ. With it: merge by majority."""
    rd = bdir(data) / "ref"

    def load(name: str) -> dict:
        return {r["id"]: {a: r[a].strip().lower() for a in ATTRS} for r in read_csv(rd / name)}

    p1, p2 = load("pass1.csv"), load("pass2.csv")
    want = {r["id"] for r in read_csv(sdir(data) / "reference_ids.csv")}
    if set(p1) != want or set(p2) != want:
        raise SystemExit("a reference pass is missing ids or has extra ones")
    diff = sorted(p for p in p1 if any(p1[p][a] != p2[p][a] for a in ATTRS))
    if not (rd / "pass3.csv").exists():
        write_csv(rd / "pass3_ids.csv", ["id"], [[p] for p in diff])
        print(f"{len(diff)} ids need pass 3 -> {rd / 'pass3_ids.csv'}")
        return
    p3 = load("pass3.csv")
    if set(p3) != set(diff):
        raise SystemExit("pass 3 ids don't match the disagreements")
    ref = majority(p1, p2, p3)
    write_csv(bdir(data) / "annot_reference.csv", ["id", *ATTRS],
              [[p, *[ref[p][a] for a in ATTRS]] for p in sorted(ref)])
    stats = {a: {"pass12_agree": sum(p1[p][a] == p2[p][a] for p in p1) / len(p1),
                 "pass12_kappa": kappa([p1[p][a] for p in sorted(p1)],
                                       [p2[p][a] for p in sorted(p1)]),
                 "unknown": sum(ref[p][a] == UNKNOWN for p in ref)} for a in ATTRS}
    (rd / "ref_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for a, v in stats.items():
        print(f"{a:13s} pass1/2 agree {v['pass12_agree']:.3f} kappa {v['pass12_kappa']:.3f} "
              f"unknown {v['unknown']}")


def cmd_gate(data: Path, b: str = "clipens") -> None:
    key = {r["id"]: r["file"] for r in read_csv(sdir(data) / "blind_key.csv")}
    files = analysis_files(data)
    if len(key) != len(files) or set(key.values()) != set(files):
        raise SystemExit("blind key does not match the experiment 07 analysis set")

    def load(who: str) -> dict:
        return {r["id"]: {a: r[a].strip().lower() for a in ATTRS}
                for r in read_csv(bdir(data) / f"annot_{who}.csv")}

    tag = TAGS[b]
    qwen, clip, ref = load("qwen"), load(b), load("reference")
    ref_ids = {r["id"] for r in read_csv(sdir(data) / "reference_ids.csv")}
    if set(qwen) != set(key) or set(clip) != set(key) or set(ref) != ref_ids:
        raise SystemExit("an annotator is missing ids or has extra ones")
    g = gate(qwen, clip, ref)
    passing = [a for a in ATTRS if g[a]["passes"]]
    rows = []
    for pid, f in sorted(key.items(), key=lambda kv: kv[1]):
        rows.append([f, *[consensus([qwen[pid][a]], [clip[pid][a]])[0] for a in ATTRS]])
    p = sdir(data) / f"attributes{tag}.csv"
    write_csv(p, ["file", *ATTRS], rows)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    res = {"gate": g, "passing": passing, "enough": len(passing) >= MIN_ATTRS,
           "attributes_sha256": sha}
    res["second_annotator"] = b
    (sdir(data) / f"gate{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for a in ATTRS:
        r = g[a]
        print(f"  {a:<13} kappa {r['kappa']:.3f}  ref {r['ref_agree']:.3f} (n {r['ref_n']})  "
              f"consensus {r['consensus_share']:.3f}  -> {'pass' if r['passes'] else 'drop'}")
    print(f"passing: {passing} ({'enough' if res['enough'] else 'fewer than 3: stop'})")
    print(f"{p} sha256 {sha}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["blind", "qwen", "clipens", "refsample", "refmerge",
                                        "pixtral", "gate"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--b", default="clipens", choices=sorted(TAGS), help="second annotator")
    ap.add_argument("--ids", default="", help="pixtral only: comma-separated ids to check")
    a = ap.parse_args()
    data = Path(a.data_dir)
    if a.command == "gate":
        cmd_gate(data, a.b)
    elif a.command == "pixtral":
        cmd_pixtral(data, [x for x in a.ids.split(",") if x] or None)
    else:
        {"blind": cmd_blind, "qwen": cmd_qwen, "clipens": cmd_clipens,
         "refsample": cmd_refsample, "refmerge": cmd_refmerge}[a.command](data)


if __name__ == "__main__":
    assert set(ENSEMBLE) <= set(PROBE_MODELS)
    main()

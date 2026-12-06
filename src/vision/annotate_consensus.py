"""Three-annotator AI consensus for the photo-type audit (experiment 04, amendment of 3.2).

    python -m src.vision.annotate_consensus blind     --data-dir D   # anonymised copies
    python -m src.vision.annotate_consensus qwen      --data-dir D   # annotator A
    python -m src.vision.annotate_consensus clipens   --data-dir D   # annotator B
    (annotator C, Claude Sonnet, writes <blind dir>/annot_sonnet.csv: id,type)
    python -m src.vision.annotate_consensus consensus --data-dir D   # 2 of 3 vote

Every command takes --name (default audit_1). Each audit gets its own folder, so a re-audit can
never pick up an earlier audit's annotations: _audit/<name>/blind/ and _audit/<name>/blind_key.csv.
audit_1 predates that and keeps its original paths, _audit/blind/ and _audit/blind_key.csv.

All annotators see only <blind dir>/<id>.jpg: random ids, longest side 768 px, no class, museum,
URL or filter output. The id -> file key stays in the key file, which no annotator reads.
consensus refuses to run unless the key matches <name>_sample.csv photo for photo and every
annotator has rated every id.

Annotator B is a zero-shot prompt-probe ensemble. The deciding version is Meta Perception
Encoder (PE-Core-L/14-336) + SigLIP v1. SigLIP 2 is left out of it on purpose, because SigLIP 2
is the filter being audited. My usual ensemble (PE + SigLIP 2 + SigLIP) also runs and is written to
annot_clipens_exact.csv as a check, never as the decision.
consensus writes _audit/<name>_labels.csv in the format `audit_photo_type score` reads, with
"no_consensus" where all three disagree.
"""
from __future__ import annotations

import argparse
import csv
import gc
import random
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TYPES = ["specimen", "specimen_with_label", "ledger", "label", "other"]

# The same definitions go to Qwen and to Sonnet, word for word.
DEFINITIONS = """You are labelling museum photos for a data audit. Pick exactly one type:
- specimen: a fossil (or a cast or mould of one) is the main subject. Scale bars, colour charts,
  numbers written on the fossil, or a small label off to the side are fine as long as the fossil
  clearly dominates the photo.
- specimen_with_label: a fossil AND a separate paper label, tag or card are both clearly visible,
  and the label takes up a substantial part of the photo.
- ledger: one or more pages of a catalogue or register book, or a handwritten or typed list.
  No fossil.
- label: a label, card or tag is the main subject. No fossil visible, or the fossil is too small
  to make out.
- other: anything else, such as a drawing, an X-ray or CT image, an empty tray or box, a scale bar
  alone, or a blank or broken image."""

QWEN_ID, QWEN_REV = "Qwen/Qwen3-VL-8B-Instruct", "0c351dd"
# name -> (loader, model id, revision). PE loads via open_clip, the SigLIPs via transformers.
PROBE_MODELS = {
    "pe": ("open_clip", "hf-hub:timm/PE-Core-L-14-336", "8eff41b"),
    "siglip": ("hf", "google/siglip-so400m-patch14-384", "9fdffc5"),
    "siglip2": ("hf", "google/siglip2-so400m-patch14-384", "e8e4872"),
}
ENSEMBLES = {"clipens": ["pe", "siglip"],                    # decides (no SigLIP 2)
             "clipens_exact": ["pe", "siglip2", "siglip"]}  # check only
PROMPTS = {
    "specimen": ["a photo of a fossil", "a museum photo of a fossil specimen with a scale bar",
                 "a photo of a fossil shell, bone, tooth or leaf"],
    "specimen_with_label": ["a photo of a fossil next to a museum label card",
                            "a fossil specimen and its paper label"],
    "ledger": ["a page of a handwritten ledger", "a scanned page of a catalogue book",
               "a typed list on paper"],
    "label": ["a museum specimen label card with text", "a paper tag with handwriting"],
    "other": ["a drawing", "an x-ray image", "an empty specimen tray", "a ruler alone",
              "a blank image"],
}


def audit_dir(data: Path, name: str) -> Path:
    # audit_1 was run before audits had their own folders, so it keeps the old paths
    return data / "_audit" if name == "audit_1" else data / "_audit" / name


def blind_dir(data: Path, name: str = "audit_1") -> Path:
    return audit_dir(data, name) / "blind"


def key_path(data: Path, name: str) -> Path:
    return audit_dir(data, name) / "blind_key.csv"


def read_csv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, header: list[str], rows: list[list]) -> None:
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def ids(data: Path, name: str) -> list[str]:
    return [r["id"] for r in read_csv(key_path(data, name))]


def cmd_blind(data: Path, name: str) -> None:
    files = [r["file"] for r in read_csv(data / "_audit" / f"{name}_sample.csv")]
    rng = random.Random(1234)
    order = list(range(len(files)))
    rng.shuffle(order)
    out = blind_dir(data, name)
    if out.exists() and any(out.glob("annot_*.csv")):
        raise SystemExit(f"{out} already has annotations; use a new --name")
    out.mkdir(parents=True, exist_ok=True)
    key = []
    for k, i in enumerate(order):
        pid = f"p{k:03d}"
        img = Image.open(data / files[i]).convert("RGB")
        img.thumbnail((768, 768))
        img.save(out / f"{pid}.jpg", quality=90)
        key.append([pid, files[i]])
    write_csv(key_path(data, name), ["id", "file"], key)
    print(f"{len(key)} anonymised photos in {out}")


def parse_type(text: str) -> str:
    t = text.strip().lower()
    for ty in sorted(TYPES, key=len, reverse=True):  # specimen_with_label before specimen
        if re.search(rf"\b{ty}\b", t):
            return ty
    return "unparsed"


@torch.inference_mode()
def cmd_qwen(data: Path, name: str) -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(QWEN_ID, revision=QWEN_REV)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_ID, revision=QWEN_REV, dtype=torch.bfloat16).to("cuda").eval()
    rows = []
    for k, pid in enumerate(ids(data, name)):
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": str(blind_dir(data, name) / f"{pid}.jpg")},
            {"type": "text", "text": DEFINITIONS + "\n\nAnswer with exactly one word from: "
             + ", ".join(TYPES) + "."}]}]
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt").to("cuda")
        out = model.generate(**inp, max_new_tokens=12, do_sample=False)
        text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        rows.append([pid, parse_type(text), text.strip()[:60]])
        if (k + 1) % 50 == 0:
            print(f"  qwen {k + 1}", flush=True)
    write_csv(blind_dir(data, name) / "annot_qwen.csv", ["id", "type", "raw"], rows)
    print("qwen:", Counter(r[1] for r in rows))


def _vec(o) -> torch.Tensor:
    return o if isinstance(o, torch.Tensor) else o.pooler_output


def load_probe_model(name: str):
    """(text_vecs, image_vecs, logit_scale) for one zero-shot model, pinned revision."""
    loader, mid, rev = PROBE_MODELS[name]
    if loader == "open_clip":
        import open_clip
        from huggingface_hub import snapshot_download

        # open_clip's hf-hub: loader always takes the hub head, so fetch the pinned revision
        # myself and load it from disk
        local = snapshot_download(mid.removeprefix("hf-hub:"), revision=rev)
        model, _, prep = open_clip.create_model_and_transforms(f"local-dir:{local}")
        tok = open_clip.get_tokenizer(f"local-dir:{local}")
        model = model.to("cuda").eval()

        def text_vecs(prompts: list[str]) -> torch.Tensor:
            return model.encode_text(tok(prompts).to("cuda")).float()

        def image_vecs(batch: list[Path]) -> torch.Tensor:
            x = torch.stack([prep(Image.open(b).convert("RGB")) for b in batch]).to("cuda")
            return model.encode_image(x).float()
    else:
        from transformers import AutoModel, AutoProcessor
        proc = AutoProcessor.from_pretrained(mid, revision=rev)
        model = AutoModel.from_pretrained(mid, revision=rev).to("cuda").eval()

        def text_vecs(prompts: list[str]) -> torch.Tensor:
            tx = proc(text=prompts, padding="max_length", max_length=64, truncation=True,
                      return_tensors="pt").to("cuda")
            return _vec(model.get_text_features(**tx)).float()

        def image_vecs(batch: list[Path]) -> torch.Tensor:
            x = proc(images=[Image.open(b).convert("RGB") for b in batch],
                     return_tensors="pt").to("cuda")
            return _vec(model.get_image_features(**x)).float()
    return text_vecs, image_vecs, model.logit_scale.exp().float()


def _probe_probs(name: str, pids: list[str], data: Path, audit: str) -> np.ndarray:
    """Softmax over the five types for one model, prompts averaged per type."""
    paths = [blind_dir(data, audit) / f"{p}.jpg" for p in pids]
    norm = torch.nn.functional.normalize
    text_vecs, image_vecs, scale = load_probe_model(name)
    t = torch.stack([norm(norm(text_vecs(PROMPTS[ty]), dim=-1).mean(0), dim=-1) for ty in TYPES])
    ims = torch.cat([norm(image_vecs(paths[i:i + 32]), dim=-1) for i in range(0, len(paths), 32)])
    return torch.softmax(scale * ims @ t.T, dim=-1).cpu().numpy()


@torch.inference_mode()
def cmd_clipens(data: Path, audit: str) -> None:
    pids = ids(data, audit)
    per = {}
    for name in PROBE_MODELS:
        per[name] = _probe_probs(name, pids, data, audit)
        gc.collect()
        torch.cuda.empty_cache()  # the model is gone once _probe_probs returns
        print(f"  {name}: {dict(Counter(TYPES[int(i)] for i in per[name].argmax(1)))}", flush=True)
    for ens, members in ENSEMBLES.items():
        probs = sum(per[m] for m in members) / len(members)
        rows = [[p, TYPES[int(pr.argmax())], *[round(float(x), 4) for x in pr]]
                for p, pr in zip(pids, probs)]
        write_csv(blind_dir(data, audit) / f"annot_{ens}.csv",
                  ["id", "type", *[f"p_{t}" for t in TYPES]], rows)
        print(f"{ens} ({' + '.join(members)}): {dict(Counter(r[1] for r in rows))}")


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def cmd_consensus(data: Path, name: str, b: str = "clipens") -> None:
    key = {r["id"]: r["file"] for r in read_csv(key_path(data, name))}
    sample = {r["file"] for r in read_csv(data / "_audit" / f"{name}_sample.csv")}
    if set(key.values()) != sample or len(key) != len(sample):
        raise SystemExit(f"{key_path(data, name)} does not match {name}_sample.csv")
    ann = {}
    for who in ("qwen", b, "sonnet"):
        ann[who] = {r["id"]: r["type"].strip() for r in read_csv(blind_dir(data, name) /
                                                                  f"annot_{who}.csv")}
    missing = {w: len(set(key) - set(a)) for w, a in ann.items()}
    extra = {w: len(set(a) - set(key)) for w, a in ann.items()}
    if any(missing.values()) or any(extra.values()):
        raise SystemExit(f"annotations missing: {missing}, ids not in this audit: {extra}")
    rows, cons = [], {}
    for pid, f in key.items():
        votes = Counter(ann[w][pid] for w in ann)
        top, n = votes.most_common(1)[0]
        cons[pid] = top if n >= 2 else "no_consensus"
        rows.append([f, cons[pid], "consensus", *[ann[w][pid] for w in ann]])
    out_name = name if b == "clipens" else f"{name}_{b}"
    write_csv(data / "_audit" / f"{out_name}_labels.csv",
              ["file", "type", "time", *[f"by_{w}" for w in ann]], rows)
    c = Counter(cons.values())
    print(f"consensus over {len(key)} photos: {dict(c.most_common())}")
    print(f"unanimous: {sum(len(set(ann[w][p] for w in ann)) == 1 for p in key)}")
    for w in ann:
        agree = sum(ann[w][p] == cons[p] for p in key) / len(key)
        print(f"  {w:<8} agrees with consensus {agree:.3f}   {dict(Counter(ann[w].values()))}")
    for a, b in combinations(ann, 2):
        k = kappa([ann[a][p] for p in key], [ann[b][p] for p in key])
        print(f"  kappa {a} vs {b}: {k:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["blind", "qwen", "clipens", "consensus"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--name", default="audit_1")
    ap.add_argument("--b", default="clipens", choices=["clipens", "clipens_exact"],
                    help="annotator B variant; clipens decides, clipens_exact is the check")
    a = ap.parse_args()
    data = Path(a.data_dir)
    {"blind": lambda: cmd_blind(data, a.name), "qwen": lambda: cmd_qwen(data, a.name),
     "clipens": lambda: cmd_clipens(data, a.name),
     "consensus": lambda: cmd_consensus(data, a.name, a.b)}[a.command]()


if __name__ == "__main__":
    main()

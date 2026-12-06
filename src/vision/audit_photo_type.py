"""Hand-label a random sample of photos by photo type, blind, to audit the SigLIP 2 filter.

Experiment 04, section 3.2. I label without seeing the filter's decision or the GBIF class, so
the audit cannot drift toward agreeing with the filter.

    python -m src.vision.audit_photo_type label --data-dir data/raw/specimen_photos/gbif_pilot
    python -m src.vision.audit_photo_type score --data-dir data/raw/specimen_photos/gbif_pilot

`label` draws the sample (300 photos, seed 7, stratified by class) once, saves it, and serves a
page on http://127.0.0.1:8765. Keys 1 to 5 pick a type and move on, Backspace goes back one. Every
answer is written to disk right away, so closing the page and coming back later is fine.

`score` joins the labels with `_filter/photo_type.csv` and checks the pre-registered gate:
of the photos the filter keeps, at least 95% are specimens (with or without label), and the
filter keeps at least 90% of the photos labelled specimens. It refuses to score unless every
photo of the sample has a label and a filter result. Photos labelled "no_consensus" (the AI vote
in annotate_consensus.py) count as filter errors on both sides for the decision, and the scores
without them are printed as well (amendment to section 3.2). `--sample` names the sample a
derived label file belongs to, e.g. `--name audit_1_clipens_exact --sample audit_1`.

The re-audit allowed by the pre-registration (150 fresh photos, seed 8) is
`--name audit_2 --n 150 --seed 8`. It never draws a photo already in another audit sample.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

TYPES = ["specimen", "specimen_with_label", "ledger", "label", "other"]
SPECIMEN = {"specimen", "specimen_with_label"}
PRECISION_GATE, RECALL_GATE = 0.95, 0.90

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Photo type audit</title>
<style>
body{margin:0;font:15px system-ui,sans-serif;background:#1b1b1b;color:#eee;display:flex;
 flex-direction:column;height:100vh}
#top{padding:8px 14px;display:flex;gap:16px;align-items:center;background:#111}
#bar{flex:1;height:6px;background:#333;border-radius:3px}#fill{height:100%;background:#4caf50;
 border-radius:3px;width:0}
#imgbox{flex:1;display:flex;align-items:center;justify-content:center;min-height:0;padding:8px}
img{max-width:100%;max-height:100%;object-fit:contain;background:#fff}
#btns{display:flex;gap:8px;justify-content:center;padding:10px;background:#111}
button{font:inherit;padding:10px 14px;border:1px solid #555;background:#2a2a2a;color:#eee;
 border-radius:6px;cursor:pointer}button.cur{border-color:#4caf50;background:#264d29}
#done{display:none;padding:40px;text-align:center;font-size:20px}
small{color:#999}
</style></head><body>
<div id="top"><span id="count"></span><div id="bar"><div id="fill"></div></div>
<small>keys 1 to 5 label, Backspace back</small></div>
<div id="imgbox"><img id="img" alt="photo"></div>
<div id="done">All photos labelled. Run the score command next.</div>
<div id="btns"></div>
<script>
const TYPES = __TYPES__;
const NAMES = {specimen:"1 specimen", specimen_with_label:"2 specimen + label",
  ledger:"3 ledger / register page", label:"4 label only", other:"5 other"};
let items = [], labels = {}, i = 0, saving = false;
const btns = document.getElementById("btns");
TYPES.forEach((t, k) => { const b = document.createElement("button"); b.textContent = NAMES[t];
  b.onclick = () => pick(t); b.id = "b_" + t; btns.appendChild(b); });
async function load() {
  const d = await (await fetch("api/state")).json();
  items = d.items; labels = d.labels;
  i = items.findIndex(f => !(f in labels)); if (i < 0) i = items.length; show();
}
function show() {
  const n = Object.keys(labels).length;
  document.getElementById("count").textContent = `${n} / ${items.length} labelled`;
  document.getElementById("fill").style.width = (100 * n / items.length) + "%";
  const fin = i >= items.length;
  document.getElementById("done").style.display = fin ? "block" : "none";
  document.getElementById("imgbox").style.display = fin ? "none" : "flex";
  if (fin) return;
  document.getElementById("img").src = "img/" + encodeURIComponent(items[i]);
  TYPES.forEach(t => document.getElementById("b_" + t).className =
    labels[items[i]] === t ? "cur" : "");
  if (i + 1 < items.length) new Image().src = "img/" + encodeURIComponent(items[i + 1]);
}
async function pick(t) {
  // one save at a time: a second key press while a save is pending is ignored, so it can't
  // move past a photo that was never labelled
  if (saving || i >= items.length) return;
  saving = true;
  const f = items[i];
  try {
    const r = await fetch("api/label", {method: "POST", body: JSON.stringify({file: f, type: t})});
    if (!r.ok) { alert("save failed, label not recorded"); return; }
    labels[f] = t; i = items.indexOf(f) + 1; show();
  } catch (err) {
    alert("save failed, label not recorded");
  } finally {
    saving = false;
  }
}
document.addEventListener("keydown", e => {
  if (saving) { e.preventDefault(); return; }
  const k = parseInt(e.key);
  if (k >= 1 && k <= TYPES.length) pick(TYPES[k - 1]);
  else if (e.key === "Backspace" && i > 0) { e.preventDefault(); i -= 1; show(); }
});
load();
</script></body></html>"""


def draw_sample(data: Path, n: int, seed: int, exclude: set[str]) -> list[str]:
    """Stratified by class: equal share per class, then fill any remainder at random."""
    with open(data / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["file"] not in exclude]
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r["file"])
    per = n // len(by)
    picked = []
    for lab in sorted(by):
        files = sorted(by[lab])
        rng.shuffle(files)
        picked += files[:per]
    rest = sorted(set(r["file"] for r in rows) - set(picked))
    rng.shuffle(rest)
    picked += rest[:n - len(picked)]
    rng.shuffle(picked)  # mixed order, so I don't label a run of one class
    return picked


def audit_paths(data: Path, name: str) -> tuple[Path, Path]:
    d = data / "_audit"
    return d / f"{name}_sample.csv", d / f"{name}_labels.csv"


def load_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["file"]: r["type"] for r in csv.DictReader(f)}  # last answer wins


def cmd_label(args: argparse.Namespace) -> None:
    data = Path(args.data_dir)
    sample_p, labels_p = audit_paths(data, args.name)
    sample_p.parent.mkdir(exist_ok=True)
    if sample_p.exists():
        with open(sample_p, encoding="utf-8", newline="") as f:
            items = [r["file"] for r in csv.DictReader(f)]
        print(f"resuming {args.name}: {len(items)} photos in the sample")
    else:
        others = set()
        for p in sample_p.parent.glob("*_sample.csv"):
            with open(p, encoding="utf-8", newline="") as f:
                others |= {r["file"] for r in csv.DictReader(f)}
        items = draw_sample(data, args.n, args.seed, others)
        with open(sample_p, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file"])
            w.writerows([[x] for x in items])
        print(f"drew {len(items)} photos (seed {args.seed}), saved to {sample_p}")
    allowed = set(items)
    page = PAGE.replace("__TYPES__", json.dumps(TYPES)).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:  # keep the console quiet
            pass

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/api/state":
                body = {"items": items, "labels": load_labels(labels_p)}
                self.send(200, json.dumps(body).encode(), "application/json")
            elif path.startswith("/img/"):
                f = unquote(path[5:])
                if f not in allowed:  # only sample photos, nothing else on disk
                    self.send(404, b"not found", "text/plain")
                    return
                self.send(200, (data / f).read_bytes(), "image/jpeg")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/label":
                self.send(404, b"not found", "text/plain")
                return
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if d.get("file") not in allowed or d.get("type") not in TYPES:
                self.send(400, b"bad label", "text/plain")
                return
            new = not labels_p.exists()
            with open(labels_p, "a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["file", "type", "time"])
                w.writerow([d["file"], d["type"], time.strftime("%Y-%m-%dT%H:%M:%S")])
            self.send(200, b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), H)
    print(f"labelling page on http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


def gate_scores(files: list[str], hand: dict[str, str],
                filt: dict[str, dict]) -> tuple[float, float, int, int]:
    """Precision of kept and recall of specimens. A no_consensus photo the filter keeps counts as
    a wrong keep, and one it drops counts as a missed specimen. Returns precision, recall and the
    number of photos in each denominator."""
    kept = [f for f in files if filt[f]["keep"] == "True"]
    spec = [f for f in files if hand[f] in SPECIMEN]
    unsure_dropped = [f for f in files if hand[f] == "no_consensus"
                      and filt[f]["keep"] != "True"]
    precision = sum(hand[f] in SPECIMEN for f in kept) / max(len(kept), 1)
    recall_den = len(spec) + len(unsure_dropped)
    recall = sum(filt[f]["keep"] == "True" for f in spec) / max(recall_den, 1)
    return precision, recall, len(kept), recall_den


def cmd_score(args: argparse.Namespace) -> None:
    data = Path(args.data_dir)
    _, labels_p = audit_paths(data, args.name)
    sample_p, _ = audit_paths(data, args.sample or args.name)
    hand = load_labels(labels_p)
    with open(data / "_filter" / "photo_type.csv", encoding="utf-8", newline="") as f:
        filt = {r["file"]: r for r in csv.DictReader(f)}
    if not sample_p.exists():
        raise SystemExit(f"no gate decision: {sample_p.name} not found (pass --sample)")
    with open(sample_p, encoding="utf-8", newline="") as f:
        files = [r["file"] for r in csv.DictReader(f)]
    unlabelled = [f for f in files if f not in hand]
    unscored = [f for f in files if f not in filt]
    stray = [f for f in hand if f not in set(files)]
    if unlabelled or unscored or stray:
        raise SystemExit(f"no gate decision: {len(unlabelled)} sample photos unlabelled, "
                         f"{len(unscored)} without a filter result, {len(stray)} labels for "
                         f"photos outside {sample_p.name}")
    precision, recall, n_kept, n_spec = gate_scores(files, hand, filt)
    unsure = [f for f in files if hand[f] == "no_consensus"]

    print(f"{args.name}: {len(files)} labelled photos, {len(unsure)} without consensus")
    cols = ["specimen", "ledger", "label", "scale_only"]
    print(f"{'label / filter':<22}" + "".join(f"{c:>12}" for c in cols) + f"{'kept':>8}")
    for t in TYPES + (["no_consensus"] if unsure else []):
        fs = [f for f in files if hand[f] == t]
        c = Counter(filt[f]["photo_type"] for f in fs)
        print(f"{t:<22}" + "".join(f"{c.get(p, 0):>12}" for p in cols)
              + f"{sum(filt[f]['keep'] == 'True' for f in fs):>8}")
    ok_p, ok_r = precision >= PRECISION_GATE, recall >= RECALL_GATE
    print(f"precision of kept: {precision:.3f} of {n_kept}  (gate {PRECISION_GATE}, "
          f"{'pass' if ok_p else 'FAIL'})")
    print(f"recall of specimens: {recall:.3f} of {n_spec}  (gate {RECALL_GATE}, "
          f"{'pass' if ok_r else 'FAIL'})")
    if unsure:
        sure = [f for f in files if hand[f] != "no_consensus"]
        p2, r2, _, _ = gate_scores(sure, hand, filt)
        print(f"without the {len(unsure)} no-consensus photos (reported, not the decision): "
              f"precision {p2:.3f}, recall {r2:.3f}")
    print("GATE PASSED" if ok_p and ok_r else "GATE FAILED, see experiment 04 section 3.2")
    kept = [f for f in files if filt[f]["keep"] == "True"]
    spec = [f for f in files if hand[f] in SPECIMEN or hand[f] == "no_consensus"]
    wrong = [f for f in kept if hand[f] not in SPECIMEN] + [f for f in spec
                                                           if filt[f]["keep"] != "True"]
    if wrong:
        print("disagreements:")
        for f in wrong:
            print(f"  {f}  label={hand[f]}  filter={filt[f]['photo_type']} keep={filt[f]['keep']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["label", "score"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--name", default="audit_1")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sample", help="sample the labels belong to (default: --name)")
    args = ap.parse_args()
    (cmd_label if args.command == "label" else cmd_score)(args)


if __name__ == "__main__":
    main()

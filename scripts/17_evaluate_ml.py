"""
FASE 5-F: Evaluasi otomatis (chrF++, chrF, BLEU) semua prediksi di outputs/ml_predictions/ + uji bootstrap berpasangan.

Nama file prediksi: <tag>__<bahasa>_<split>.jsonl  (dibuat 16_generate_ml.py / 19_nllb_baseline.py)

Pemakaian:
  python scripts/17_evaluate_ml.py scores                      # -> outputs/ml_results.csv (semua prediksi)
  python scripts/17_evaluate_ml.py table --split test          # tabel tag x bahasa (chrF++), seed digabung: rata-rata +- SD
  python scripts/17_evaluate_ml.py compare --a TAG_A --b TAG_B --lang javanese --split test   # bootstrap berpasangan
Catatan: skor dihitung pada kolom `hyp` (hanya dirapikan FORMAT-nya) terhadap `ref`; sacreBLEU 2.x, tokenisasi bawaan.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PRED_DIR = Path("outputs/ml_predictions")
OUT_CSV = Path("outputs/ml_results.csv")
FILE_RE = re.compile(r"^(?P<tag>.+)__(?P<lang>[a-z_]+)_(?P<split>train|validation|test)\.jsonl$")


def read_preds(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda r: r["id"])
    return rows


def metrics(hyps, refs):
    from sacrebleu.metrics import BLEU, CHRF
    return {
        "chrf2": CHRF(word_order=2).corpus_score(hyps, [refs]).score,
        "chrf": CHRF().corpus_score(hyps, [refs]).score,
        "bleu": BLEU().corpus_score(hyps, [refs]).score,
    }


def cmd_scores(args):
    out = []
    for p in sorted(PRED_DIR.glob("*.jsonl")):
        m = FILE_RE.match(p.name)
        if not m:
            continue
        rows = read_preds(p)
        hyps, refs = [r["hyp"] for r in rows], [r["ref"] for r in rows]
        sc = metrics(hyps, refs)
        out.append({"tag": m["tag"], "lang": m["lang"], "split": m["split"], "n": len(rows),
                    "empty": sum(1 for h in hyps if not h), "hit_max": sum(1 for r in rows if r.get("hit_max")),
                    **{k: round(v, 2) for k, v in sc.items()}})
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["tag", "lang", "split", "n", "empty", "hit_max", "chrf2", "chrf", "bleu"])
        w.writeheader()
        w.writerows(out)
    print(f"[OK] {len(out)} kondisi -> {OUT_CSV}")


def cmd_table(args):
    if not OUT_CSV.exists():
        sys.exit("Jalankan `scores` dulu.")
    rows = [r for r in csv.DictReader(open(OUT_CSV, encoding="utf-8")) if r["split"] == args.split]
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        base = re.sub(r"_s\d+$", "", r["tag"])
        groups[base][r["lang"]].append(float(r[args.metric]))
    langs = sorted({r["lang"] for r in rows})
    print("tag," + ",".join(langs) + ",mean")
    for tag in sorted(groups):
        cells, vals = [], []
        for l in langs:
            v = groups[tag].get(l)
            if v:
                cells.append(f"{np.mean(v):.2f}" + (f"±{np.std(v, ddof=1):.2f}" if len(v) > 1 else ""))
                vals.append(np.mean(v))
            else:
                cells.append("")
        print(f"{tag}," + ",".join(cells) + f",{np.mean(vals):.2f}" if vals else f"{tag},")


def cmd_compare(args):
    from sacrebleu.metrics import CHRF
    pa = PRED_DIR / f"{args.a}__{args.lang}_{args.split}.jsonl"
    pb = PRED_DIR / f"{args.b}__{args.lang}_{args.split}.jsonl"
    A, B = read_preds(pa), read_preds(pb)
    if [r["id"] for r in A] != [r["id"] for r in B]:
        sys.exit("Kalimat tidak sejajar antara dua sistem.")
    ha, hb = [r["hyp"] for r in A], [r["hyp"] for r in B]
    refs = [r["ref"] for r in A]
    chrf = CHRF(word_order=2)
    obs = chrf.corpus_score(hb, [refs]).score - chrf.corpus_score(ha, [refs]).score
    rng = np.random.default_rng(args.seed)
    n, diffs = len(refs), []
    for _ in range(args.n_boot):
        idx = rng.integers(0, n, n)
        r_ = [refs[i] for i in idx]
        diffs.append(chrf.corpus_score([hb[i] for i in idx], [r_]).score - chrf.corpus_score([ha[i] for i in idx], [r_]).score)
    d = np.array(diffs)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = (np.sum(d <= 0) + 1) / (len(d) + 1) if obs > 0 else (np.sum(d >= 0) + 1) / (len(d) + 1)
    print(f"{args.lang} {args.split}: chrF++({args.b}) - chrF++({args.a}) = {obs:+.2f} | 95% CI [{lo:+.2f}, {hi:+.2f}] "
          f"| p~{p:.4f} (bootstrap {args.n_boot}x)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("scores")
    p = sub.add_parser("table"); p.add_argument("--split", default="test"); p.add_argument("--metric", default="chrf2")
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--lang", required=True); p.add_argument("--split", default="test")
    p.add_argument("--n-boot", type=int, default=500); p.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    {"scores": cmd_scores, "table": cmd_table, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()

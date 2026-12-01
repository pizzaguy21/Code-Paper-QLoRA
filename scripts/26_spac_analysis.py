"""
FASE 6-C (SPAC): Analisis untuk paper ACIIDS. Membaca outputs/ml_results.csv (hasil `17_evaluate_ml.py scores`).

Subperintah:
  main      : tabel utama (sistem x bahasa, chrF++ rata-rata seed +- SD) pada k tertentu, dengan B10 (best single dipilih di
              VALIDATION) dan B11 (oracle, dipilih di test) dihitung dari tag dxfer_*; keluaran CSV + baris LaTeX
  transfer  : atlas transfer 5x5 (chrF++ test; diagonal = dalam-bahasa pool first), keuntungan vs zero-shot, korelasi Spearman
              antara kemiripan profil sigma(t,s) dan keuntungan (gabungan 20 pasangan + uji permutasi), kecocokan top-1
Contoh:
  python scripts/17_evaluate_ml.py scores
  python scripts/26_spac_analysis.py main --k 64
  python scripts/26_spac_analysis.py transfer
Semua angka berasal dari prediksi yang tercatat; bila sebuah tag belum ada, selnya "--" (bukan diisi).
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from common_ml import MAIN_LANGS, short_model

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RESULTS = Path("outputs/ml_results.csv")
OUT = Path("outputs/analysis")
PROFILE = Path("outputs/similarity/profile_cos_u50_disjoint.json")


def load(results, metric="chrf2"):
    """-> {(tag_tanpa_seed, lang, split): [skor per seed]}"""
    d = defaultdict(list)
    for r in csv.DictReader(open(results, encoding="utf-8")):
        d[(re.sub(r"_s\d+$", "", r["tag"]), r["lang"], r["split"])].append(float(r[metric]))
    return d


def cell(vals):
    if not vals:
        return None, "--"
    m = float(np.mean(vals))
    return m, f"{m:.2f}" + (f" ± {np.std(vals, ddof=1):.2f}" if len(vals) > 1 else "")


def best_single(d, split_sel, split_eval):
    """Untuk tiap target pilih sumber terbaik menurut split_sel; kembalikan skor di split_eval."""
    out = {}
    for t in MAIN_LANGS:
        cands = {s: np.mean(d[(f"dxfer_{s}", t, split_sel)]) for s in MAIN_LANGS if s != t and d.get((f"dxfer_{s}", t, split_sel))}
        if not cands:
            continue
        s_best = max(cands, key=cands.get)
        v = d.get((f"dxfer_{s_best}", t, split_eval))
        out[t] = (s_best, float(np.mean(v)) if v else None)
    return out


def cmd_main(args):
    d = load(args.results)
    sm = short_model(args.model)
    k, tau = args.k, args.tau
    systems = [
        ("B1  NLLB-600M zero-shot", "nllb600m_zs"), ("B2  NLLB-1.3B zero-shot", "nllb1.3b_zs"),
        ("B3  Qwen zero-shot", f"zs_{sm}"), ("B4  Qwen 5-shot ICL", f"icl5_{sm}"),
        (f"B5  Target-only k={k}", f"d_cold_k{k}"),
        ("B6  Uniform exact (k=0)", "dzsmerge_uniform4"), ("B7  Uniform factor-wise (k=0)", "dzsmerge_naive4"),
        ("B8  TIES (k=0)", "dzsmerge_ties4"), (f"B9  LoraHub-style ES k={k}", f"d_es_k{k}"),
        ("B12 Random adapters (k=0)", "dzsmerge_random4"),
        (f"SPAC prior-only tau={tau} (k=0)", f"dzsmerge_prior_t{tau}"), (f"SPAC learned k={k}", f"d_spac_k{k}"),
        ("SPAC anti-prior (k=0)", "dzsmerge_antiprior_t1.0"), (f"SPAC+W warm-start k={k}", f"d_abl_A8_warm_k{k}"),
    ]
    rows = []
    for name, tag in systems:
        cells, means = [], []
        for l in MAIN_LANGS:
            m, txt = cell(d.get((tag, l, "test")))
            cells.append(txt)
            means.append(m)
        avg = float(np.mean(means)) if all(m is not None for m in means) else None
        rows.append((name, cells, avg))
    bs_val, bs_orc = best_single(d, "validation", "test"), best_single(d, "test", "test")
    for name, bs in (("B10 Best single (selected on validation)", bs_val), ("B11 Oracle best single (selected on test)", bs_orc)):
        cells = [f"{bs[l][1]:.2f} ({bs[l][0][:3]})" if l in bs and bs[l][1] is not None else "--" for l in MAIN_LANGS]
        vals = [bs[l][1] for l in MAIN_LANGS if l in bs and bs[l][1] is not None]
        rows.append((name, cells, float(np.mean(vals)) if len(vals) == len(MAIN_LANGS) else None))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"main_k{k}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system"] + MAIN_LANGS + ["macro_avg"])
        for name, cells, avg in rows:
            w.writerow([name] + cells + ["--" if avg is None else f"{avg:.2f}"])
    print(f"{'system':44}" + "".join(f"{l[:9]:>16}" for l in MAIN_LANGS) + f"{'avg':>8}")
    for name, cells, avg in rows:
        print(f"{name:44}" + "".join(f"{c:>16}" for c in cells) + f"{'--' if avg is None else format(avg, '.2f'):>8}")
    print(f"\n[OK] {OUT / f'main_k{k}.csv'}  (kolom '(xxx)' pada B10/B11 = sumber terpilih)")


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def cmd_transfer(args):
    d = load(args.results)
    sm = short_model(args.model)
    sim = json.loads(PROFILE.read_text(encoding="utf-8"))
    idx = {l: i for i, l in enumerate(sim["langs"])}
    L = MAIN_LANGS
    M = np.full((len(L), len(L)), np.nan)          # baris = sumber, kolom = target
    zs = {}
    for j, t in enumerate(L):
        v = d.get((f"zs_{sm}", t, "test"))
        zs[t] = float(np.mean(v)) if v else np.nan
        for i, s in enumerate(L):
            key = "dinlang_first250" if s == t else f"dxfer_{s}"
            v = d.get((key, t, "test"))
            M[i, j] = float(np.mean(v)) if v else np.nan
    print("chrF++ test (baris = adapter sumber, kolom = target; diagonal = dalam-bahasa, 250 kalimat)")
    print(" " * 12 + "".join(f"{t[:9]:>11}" for t in L))
    for i, s in enumerate(L):
        print(f"{s[:11]:>12}" + "".join(f"{M[i, j]:>11.2f}" for j in range(len(L))))
    print("zero-shot  " + "".join(f"{zs[t]:>11.2f}" for t in L))
    pairs = [(s, t) for s in L for t in L if s != t and not np.isnan(M[L.index(s), L.index(t)]) and not np.isnan(zs[t])]
    if len(pairs) < 6:
        print("\nBelum cukup pasangan untuk korelasi.")
        return
    sig = np.array([sim["matrix"][idx[t]][idx[s]] for s, t in pairs])
    gain = np.array([M[L.index(s), L.index(t)] - zs[t] for s, t in pairs])
    rho = spearman(sig, gain)
    rng = np.random.default_rng(0)
    perm = [spearman(rng.permutation(sig), gain) for _ in range(args.n_perm)]
    p = (np.sum(np.abs(perm) >= abs(rho)) + 1) / (len(perm) + 1)
    top1 = []
    for t in L:
        cs = [s for s in L if s != t and (s, t) in pairs]
        if len(cs) >= 2:
            top1.append(max(cs, key=lambda s: sim["matrix"][idx[t]][idx[s]]) == max(cs, key=lambda s: M[L.index(s), L.index(t)]))
    print(f"\nSpearman(sigma, keuntungan transfer) pada {len(pairs)} pasangan: rho = {rho:+.3f} | p (permutasi {args.n_perm}x) = {p:.4f}")
    print(f"Top-1: sumber paling mirip = sumber terbaik pada {sum(top1)}/{len(top1)} target (kebetulan = 25%)")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "transfer_atlas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "target", "sigma", "chrf2", "zero_shot", "gain"])
        for (s, t), sg, g in zip(pairs, sig, gain):
            w.writerow([s, t, f"{sg:.4f}", f"{M[L.index(s), L.index(t)]:.2f}", f"{zs[t]:.2f}", f"{g:.2f}"])
    print(f"[OK] {OUT / 'transfer_atlas.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["main", "transfer"])
    ap.add_argument("--results", default=str(RESULTS))
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--tau", default="1.0")
    ap.add_argument("--n-perm", type=int, default=10000)
    args = ap.parse_args()
    {"main": cmd_main, "transfer": cmd_transfer}[args.cmd](args)


if __name__ == "__main__":
    main()

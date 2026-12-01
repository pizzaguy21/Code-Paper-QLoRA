"""
FASE 5-I: Analisis hasil untuk paper (membaca outputs/ml_results.csv dari 17_evaluate_ml.py scores).

Subperintah (semua keluaran -> outputs/analysis/):
  transfer   : matriks transfer sumber x target (chrF++ test; diagonal = adapter dalam-bahasa) + keuntungan vs zero-shot
  simcorr    : korelasi Spearman antara kemiripan sigma(s,t) dan keuntungan transfer (rho gabungan, rho per target,
               top-1 agreement), CI bootstrap kluster per target
  merge      : tabel metode penggabungan zero-shot (best-single dipilih di VALIDATION, uniform, SimMerge, naive A/B, TIES)
  fewshot    : kurva k vs chrF++ (cold / warm-uniform / warm-sim), selisih berpasangan, dan "data equivalen" (k_equiv)
Contoh:
  python scripts/17_evaluate_ml.py scores
  python scripts/21_analysis.py transfer
  python scripts/21_analysis.py simcorr
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common_ml import EXTRA_SOURCE, MAIN_LANGS

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
RES = Path("outputs/ml_results.csv")
SIM = Path("outputs/similarity")
OUT = Path("outputs/analysis")
METRIC = "chrf2"


def load():
    if not RES.exists():
        sys.exit("Jalankan: python scripts/17_evaluate_ml.py scores")
    OUT.mkdir(parents=True, exist_ok=True)
    return pd.read_csv(RES)


def score(df, tag, lang, split="test"):
    r = df[(df.tag == tag) & (df.lang == lang) & (df.split == split)]
    return float(r[METRIC].iloc[0]) if len(r) else np.nan


def zs_tag(df):
    c = [t for t in df.tag.unique() if t.startswith("zs_")]
    return c[0] if c else None


def transfer_table(df, split="test"):
    srcs = MAIN_LANGS + EXTRA_SOURCE
    M = pd.DataFrame(index=srcs, columns=MAIN_LANGS, dtype=float)
    for t in MAIN_LANGS:
        for s in srcs:
            tag = f"xfer_{s}" if s != t else "inlang_cold_k500_s42"
            M.loc[s, t] = score(df, tag, t, split)
    zs = zs_tag(df)
    base = pd.Series({t: score(df, zs, t, split) for t in MAIN_LANGS}) if zs else pd.Series(np.nan, index=MAIN_LANGS)
    return M, base


def cmd_transfer(args):
    df = load()
    M, base = transfer_table(df)
    M.loc["(zero-shot base)"] = base
    M.round(2).to_csv(OUT / "transfer_matrix.csv")
    gain = M.drop(index="(zero-shot base)").sub(base, axis=1)
    gain.round(2).to_csv(OUT / "transfer_gain.csv")
    print("chrF++ (test): baris = adapter sumber, kolom = bahasa target (diagonal = dalam-bahasa)")
    print(M.round(1).to_string())
    print("\nKeuntungan terhadap zero-shot (chrF++):")
    print(gain.round(1).to_string())
    lines = ["\\begin{tabular}{l" + "r" * len(MAIN_LANGS) + "}", "\\hline",
             "Source \\textbackslash{} Target & " + " & ".join(t[:3].capitalize() for t in MAIN_LANGS) + " \\\\", "\\hline"]
    for s in M.index:
        lines.append(f"{s.capitalize()} & " + " & ".join("--" if pd.isna(v) else f"{v:.1f}" for v in M.loc[s]) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    (OUT / "transfer_matrix.tex").write_text("\n".join(lines), encoding="utf-8")


def sim_pairs(df, name):
    d = json.loads((SIM / f"{name}.json").read_text(encoding="utf-8"))
    idx = {l: i for i, l in enumerate(d["langs"])}
    M, base = transfer_table(df)
    rows = []
    for t in MAIN_LANGS:
        for s in MAIN_LANGS + EXTRA_SOURCE:
            if s == t or pd.isna(M.loc[s, t]) or pd.isna(base[t]):
                continue
            rows.append({"target": t, "source": s, "sigma": d["matrix"][idx[t]][idx[s]], "gain": M.loc[s, t] - base[t]})
    return pd.DataFrame(rows)


def spearman(x, y):
    return float(pd.Series(x).corr(pd.Series(y), method="spearman"))


def cmd_simcorr(args):
    df = load()
    rng = np.random.default_rng(0)
    out = []
    for name in ("lexical_chrf", "lexical_vocab", "cka_base", "adapter_cos"):
        if not (SIM / f"{name}.json").exists():
            continue
        P = sim_pairs(df, name)
        if len(P) < 6:
            continue
        rho = spearman(P.sigma, P.gain)
        per_t = {t: spearman(g.sigma, g.gain) for t, g in P.groupby("target") if len(g) >= 3}
        top1 = np.mean([g.sort_values("sigma").iloc[-1].source == g.sort_values("gain").iloc[-1].source
                        for _, g in P.groupby("target")])
        tg = list(P.target.unique())
        boots = []
        for _ in range(2000):                                     # bootstrap kluster per target
            pick = rng.choice(tg, len(tg))
            Q = pd.concat([P[P.target == t] for t in pick])
            v = spearman(Q.sigma, Q.gain)
            if not np.isnan(v):
                boots.append(v)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out.append({"similarity": name, "n_pairs": len(P), "rho_pooled": round(rho, 3), "ci95_lo": round(lo, 3),
                    "ci95_hi": round(hi, 3), "rho_per_target_mean": round(float(np.nanmean(list(per_t.values()))), 3),
                    "top1_agreement": round(float(top1), 2)})
    R = pd.DataFrame(out)
    R.to_csv(OUT / "sim_correlation.csv", index=False)
    print(R.to_string(index=False))
    print("\nrho > 0: sumber yang lebih mirip memberi keuntungan transfer lebih besar. n_pair kecil -> CI lebar; laporkan apa adanya.")


def cmd_merge(args):
    df = load()
    zs = zs_tag(df)
    rows = {}

    def put(name, fn):
        rows[name] = {t: fn(t) for t in MAIN_LANGS}

    if zs:
        put("zero-shot base", lambda t: score(df, zs, t))
    put("in-language adapter (k=500)", lambda t: score(df, "inlang_cold_k500_s42", t))

    def best_single(t):
        cand = {s: score(df, f"xfer_{s}", t, "validation") for s in MAIN_LANGS + EXTRA_SOURCE if s != t}
        cand = {k: v for k, v in cand.items() if not np.isnan(v)}
        if not cand:
            return np.nan
        return score(df, f"xfer_{max(cand, key=cand.get)}", t, "test")

    put("best single source (chosen on validation)", best_single)
    for tag in sorted(t for t in df.tag.unique() if t.startswith("zsmerge_")):
        put(tag.replace("zsmerge_", "merge: "), lambda t, tag=tag: score(df, tag, t))
    T = pd.DataFrame(rows).T
    T["mean"] = T.mean(axis=1)
    T.round(2).to_csv(OUT / "merge_table.csv")
    print(T.round(1).to_string())
    # pilihan tau/ukuran kemiripan di VALIDATION (jangan dipilih di test)
    val = {tag: np.nanmean([score(df, tag, t, "validation") for t in MAIN_LANGS])
           for tag in df.tag.unique() if tag.startswith("zsmerge_sim") or tag == "zsmerge_uniform4"}
    if val:
        print("\nRata-rata chrF++ VALIDATION (untuk memilih konfigurasi SimMerge):")
        for k, v in sorted(val.items(), key=lambda kv: -kv[1]):
            print(f"  {k:24s} {v:.2f}")


def cmd_fewshot(args):
    df = load()
    pat = re.compile(r"^fs_(cold|warmuniform|warmsim|warmrand)_k(\d+)_s(\d+)$")
    rec = []
    for _, r in df[df.split == "test"].iterrows():
        m = pat.match(r.tag)
        if m:
            rec.append({"cond": m[1], "k": int(m[2]), "seed": int(m[3]), "lang": r.lang, "score": r[METRIC]})
    F = pd.DataFrame(rec)
    if F.empty:
        sys.exit("Belum ada hasil few-shot (tahap E).")
    # rata-rata antar-seed per bahasa, lalu antar bahasa (SD antar-bahasa dilaporkan terpisah)
    per_lang = F.groupby(["cond", "k", "lang"]).score.mean().reset_index()
    curve = per_lang.groupby(["cond", "k"]).score.agg(["mean", "std", "count"]).round(2).reset_index()
    curve.to_csv(OUT / "fewshot_curve.csv", index=False)
    print(curve.to_string(index=False))
    # selisih berpasangan (warm - cold) per bahasa dan k
    piv = per_lang.pivot_table(index=["k", "lang"], columns="cond", values="score")
    for w in ("warmuniform", "warmsim", "warmrand"):
        if w in piv:
            piv[f"d_{w}"] = piv[w] - piv["cold"]
    piv.round(2).to_csv(OUT / "fewshot_pairs.csv")
    print("\nSelisih rata-rata (warm - cold) per k:")
    print(piv[[c for c in piv.columns if c.startswith("d_")]].groupby("k").mean().round(2).to_string())
    # data equivalen: k_cold yang menyamai skor warm pada k=100 (interpolasi linear di log k; cold k=500 = adapter dalam-bahasa)
    eq = []
    for t in MAIN_LANGS:
        pts = {int(k): v for k, v in per_lang[(per_lang.cond == "cold") & (per_lang.lang == t)].set_index("k").score.items()}
        full = score(df, "inlang_cold_k500_s42", t)
        if not np.isnan(full):
            pts[500] = full
        ks = sorted(pts)
        for w in ("warmuniform", "warmsim"):
            x = per_lang[(per_lang.cond == w) & (per_lang.k == 100) & (per_lang.lang == t)].score
            if len(x) and len(ks) >= 2:
                v = float(x.iloc[0])
                ys = [pts[k] for k in ks]
                if not all(np.diff(ys) > 0):
                    ke, note = np.nan, "cold curve not monotone"
                elif v >= ys[-1]:
                    ke, note = float(ks[-1]), f"warm >= cold at k={ks[-1]} (k_equiv is a lower bound)"
                elif v <= ys[0]:
                    ke, note = float(ks[0]), f"warm <= cold at k={ks[0]} (k_equiv is an upper bound)"
                else:
                    ke, note = round(float(np.exp(np.interp(v, ys, np.log(ks)))), 0), "interpolated"
                eq.append({"lang": t, "cond": w, "warm_score_k100": round(v, 2), "k_equiv": ke, "note": note})
    if eq:
        E = pd.DataFrame(eq)
        E.to_csv(OUT / "fewshot_k_equiv.csv", index=False)
        print("\nk_equiv: jumlah contoh cold-start yang menyamai warm-start dengan k=100 (NaN bila kurva cold tidak monoton):")
        print(E.to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for cond, lab, mk in (("cold", "Cold-start LoRA", "o"), ("warmuniform", "Warm-start (uniform)", "s"), ("warmsim", "Warm-start (SimMerge)", "^"), ("warmrand", "Warm-start (random adapters)", "x")):
            c = curve[curve.cond == cond]
            ax.errorbar(c.k, c["mean"], yerr=c["std"], marker=mk, capsize=2, label=lab)
        ax.set_xscale("log"); ax.set_xlabel("target training sentences (k)"); ax.set_ylabel("chrF++ (test, mean over 5 languages)")
        ax.legend(frameon=False, fontsize=8); fig.tight_layout()
        fig.savefig(OUT / "fewshot_curve.png", dpi=200)
        print(f"[OK] {OUT / 'fewshot_curve.png'}")
    except ImportError:
        print("matplotlib tidak terpasang; lewati gambar.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["transfer", "simcorr", "merge", "fewshot"])
    args = ap.parse_args()
    {"transfer": cmd_transfer, "simcorr": cmd_simcorr, "merge": cmd_merge, "fewshot": cmd_fewshot}[args.cmd](args)


if __name__ == "__main__":
    main()

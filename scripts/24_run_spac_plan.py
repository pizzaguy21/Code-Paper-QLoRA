"""
FASE 6-B (SPAC): Orkestrator eksperimen paper ACIIDS (protokol saling-lepas). Melewati pekerjaan yang sudah selesai,
aman diputus dan dilanjutkan, seperti 18_run_plan.py (kelas Job dipakai ulang).

Protokol: adapter SUMBER dilatih pada train[0:250] (pool first); kalimat berlabel TARGET (k) diambil dari train[250:500]
(pool second); profil kemiripan target dari 50 kalimat tanpa label di pool second. Uji = test (400 kalimat).

Tahap:
  A   latih adapter sumber (pool first, k=250) untuk 5 bahasa                                         [GPU]
  A2  latih adapter k=500 (pool all) untuk 5 bahasa: batas atas dalam-bahasa + ablasi A9              [GPU]
  B   baseline & atlas transfer: zero-shot, adapter sumber -> target, dalam-bahasa (test+validation)  [GPU]
  C   kemiripan: profil n-gram (disjoint) dan leksikal                                                 [CPU]
  D   merging zero-shot k=0: uniform, prior SPAC (tau 0.5/1/2), naive A/B, TIES, anti-kemiripan, adapter acak [GPU]
  H   pemilihan hiper-parameter (tau, lam) lewat NLL validasi, k=64                                    [GPU]
  E   few-shot utama k in {16,64,250}: target-only, SPAC (bobot dipelajari), gaya-LoraHub (ES)         [GPU]
  G   ablasi pada k=64 (A1,A3,A4,A5,A6,A7,A8,A9,A10)                                                   [GPU]
  N   baseline NLLB-200 600M dan 1.3B zero-shot                                                        [GPU]

Pemakaian (dari akar proyek, venv aktif):
  python scripts/24_run_spac_plan.py list --stages A,B,C,D
  python scripts/24_run_spac_plan.py run  --stages A --max-jobs 1        # ukur waktu nyata dulu!
  python scripts/24_run_spac_plan.py hp                                  # ringkas stage H -> tau, lam terbaik
  python scripts/24_run_spac_plan.py run  --stages E --tau 1.0 --lam 1.0 --seeds 42
  python scripts/24_run_spac_plan.py run  --stages E --seeds 43,44       # seed tambahan
Estimasi waktu BELUM diukur. Urutan prioritas jika waktu mepet: A, C, B, D, N, H, E(seed 42), G(A1,A3,A4), E(seed 43,44).
"""
import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common_ml import MAIN_LANGS, adapter_name, short_model

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PY = sys.executable
S = Path(__file__).parent
ADP, MERGED, PRED, SIM, SPAC = (Path("outputs/adapters"), Path("outputs/merged"), Path("outputs/ml_predictions"),
                                Path("outputs/similarity"), Path("outputs/spac"))
R = 16
PROFILE = "profile_cos_u50_disjoint"
Job = importlib.import_module("18_run_plan").Job
SIM_MOD = importlib.import_module("15_similarity")


def build_jobs(model, tau, lam, seeds, ks, hp_grid):
    sm = short_model(model)
    targets = MAIN_LANGS
    jobs = []

    def adir(lang, k, seed=42, pool="first", init="cold"):
        return ADP / adapter_name(model, lang, k, init, seed, R, pool)

    def srcs_of(t):
        return [s for s in targets if s != t]

    def pdone(tag, lang, split):
        return PRED / f"{tag}__{lang}_{split}.meta.json"

    def gen(stage, tag, lang, split, adapter=None, needs=()):
        cmd = [PY, S / "16_generate_ml.py", "--lang", lang, "--split", split, "--tag", tag, "--model", model]
        nd = list(needs)
        if adapter:
            cmd += ["--adapter", str(adapter)]
            nd.append(Path(adapter) / "adapter_config.json")
        return Job(f"gen:{tag}:{lang}:{split}", stage, pdone(tag, lang, split), nd, cmd)

    def train(stage, lang, k, seed, pool, init="cold", init_adapter=None):
        cmd = [PY, S / "13_train_lang_adapter.py", "--lang", lang, "--train-size", k, "--seed", seed,
               "--model", model, "--lora-r", R, "--pool", pool]
        needs = []
        if init_adapter:
            cmd += ["--init-adapter", init_adapter, "--init-tag", init]
            needs.append(Path(init_adapter) / "adapter_config.json")
        return Job(f"train:{lang}:k{k}:{init}:s{seed}:{pool}", stage,
                   adir(lang, k, seed, pool, init if init_adapter else "cold") / "adapter_config.json", needs, cmd)

    def merge_weights_job(stage, jid, out, srcs, src_dirs, weights, method="weighted", compress=0, needs=()):
        def f():
            cmd = [PY, S / "14_merge_adapters.py", "--adapters"] + [str(d) for d in src_dirs]
            cmd += ["--weights"] + [f"{x:.8f}" for x in weights] + ["--method", method, "--out", str(out)]
            if compress:
                cmd += ["--compress-rank", str(compress)]
            subprocess.run(cmd, check=True)
        return Job(jid, stage, Path(out) / "adapter_config.json", [Path(d) / "adapter_config.json" for d in src_dirs] + list(needs), fn=f)

    def prior_weights(t, srcs, tau_, negate=False):
        d = json.loads((SIM / f"{PROFILE}.json").read_text(encoding="utf-8"))
        idx = {l: i for i, l in enumerate(d["langs"])}
        sig = [(-1 if negate else 1) * d["matrix"][idx[t]][idx[s]] for s in srcs]
        return SIM_MOD.sim_weights(sig, float("inf") if tau_ == "inf" else float(tau_))

    def learn_job(stage, run, t, k, seed, extra=(), src_pool="first", needs_extra=()):
        wpath = SPAC / run / "weights.json"
        cmd = [PY, S / "23_spac_learn.py", "--lang", t, "--train-size", k, "--pool", "second", "--seed", seed, "--model", model,
               "--source-pool", src_pool, "--prior-matrix", SIM / f"{PROFILE}.json", "--run-name", run] + list(extra)
        k_src = 500 if src_pool == "all" else 250
        needs = [adir(s, k_src, 42, src_pool) / "adapter_config.json" for s in srcs_of(t)] + [SIM / f"{PROFILE}.json"] + list(needs_extra)
        return Job(f"learn:{run}", stage, wpath, needs, cmd)

    def grouped_merge_job(stage, run, t, out, src_pool="first", compress=0, n_sources=0):
        wpath = SPAC / run / "weights.json"

        def f():
            w = json.loads(wpath.read_text(encoding="utf-8"))
            dirs = w["adapters"]
            cmd = [PY, S / "14_merge_adapters.py", "--adapters"] + dirs + ["--group-weights", str(wpath), "--out", str(out)]
            if compress:
                cmd += ["--compress-rank", str(compress)]
            subprocess.run(cmd, check=True)
        return Job(f"merge:{run}:{'c' + str(compress) if compress else 'exact'}", stage, Path(out) / "adapter_config.json", [wpath], fn=f)

    # ---------------- A / A2 ----------------
    for l in targets:
        jobs.append(train("A", l, 250, 42, "first"))
        jobs.append(train("A2", l, 500, 42, "all"))

    # ---------------- B ----------------
    for t in targets:
        for sp in ("test", "validation"):
            jobs.append(gen("B", f"zs_{sm}", t, sp))
            jobs.append(gen("B", "dinlang_first250", t, sp, adir(t, 250)))
            for s in srcs_of(t):
                jobs.append(gen("B", f"dxfer_{s}", t, sp, adir(s, 250)))
        jobs.append(gen("B", "dinlang_all500", t, "test", adir(t, 500, 42, "all")))
        jobs.append(Job(f"gen:icl5_{sm}:{t}:test", "B", pdone(f"icl5_{sm}", t, "test"), [],
                        [PY, S / "16_generate_ml.py", "--lang", t, "--split", "test", "--tag", f"icl5_{sm}",
                         "--model", model, "--shots", 5]))

    # ---------------- C ----------------
    jobs.append(Job("sim:profile", "C", SIM / f"{PROFILE}.json", [],
                    [PY, S / "15_similarity.py", "profile", "--source-pool", "first", "--target-pool", "second",
                     "--n-unlabeled", 50, "--name", PROFILE]))
    jobs.append(Job("sim:lexical", "C", SIM / "lexical_chrf.json", [], [PY, S / "15_similarity.py", "lexical"]))

    # ---------------- D ----------------
    out_r = MERGED / f"{sm}_drandom4_s42"
    jobs.append(Job("merge:drandom4", "D", out_r / "adapter_config.json", [adir("javanese", 250) / "adapter_config.json"],
                    [PY, S / "22_random_adapter.py", "--template", adir("javanese", 250), "--n", 4, "--seed", 42, "--out", out_r]))
    for t in targets:
        jobs.append(gen("D", "dzsmerge_random4", t, "test", out_r))
        srcs = srcs_of(t)
        dirs = [adir(s, 250) for s in srcs]
        variants = [("uniform4", "weighted", [0.25] * 4, ()), ("naive4", "naive_ab", [0.25] * 4, ()),
                    ("ties4", "ties", [0.25] * 4, ())]
        for tg in ("0.5", "1.0", "2.0"):
            variants.append((f"prior_t{tg}", "weighted", None, tg))
        variants.append(("antiprior_t1.0", "weighted", None, "neg1.0"))
        for tag, method, w, tg in variants:
            out = MERGED / f"{sm}_{t}_d{tag}"
            if w is None:
                neg = str(tg).startswith("neg")
                tau_v = str(tg).replace("neg", "")
                job_fn = None
                needs = [SIM / f"{PROFILE}.json"] + [d / "adapter_config.json" for d in dirs]

                def mk(t=t, out=out, srcs=srcs, dirs=dirs, tau_v=tau_v, neg=neg):
                    def f():
                        w_ = prior_weights(t, srcs, tau_v, neg)
                        cmd = [PY, S / "14_merge_adapters.py", "--adapters"] + [str(d) for d in dirs] + \
                              ["--weights"] + [f"{x:.8f}" for x in w_] + ["--method", "weighted", "--out", str(out)]
                        subprocess.run(cmd, check=True)
                    return f
                jobs.append(Job(f"merge:{t}:d{tag}", "D", out / "adapter_config.json", needs, fn=mk()))
            else:
                jobs.append(merge_weights_job("D", f"merge:{t}:d{tag}", out, srcs, dirs, w, method))
            for sp in (("test", "validation") if tag.startswith("prior_t") or tag == "uniform4" else ("test",)):
                jobs.append(gen("D", f"dzsmerge_{tag}", t, sp, out))

    # ---------------- H: pemilihan tau, lam (NLL validasi) ----------------
    for t in targets:
        for tg, lm in hp_grid:
            run = f"{sm}_{t}_hp_tau{tg}_lam{lm}_k64_s42"
            jobs.append(learn_job("H", run, t, 64, 42, ["--tau", tg, "--lam", lm]))

    # ---------------- E: few-shot utama ----------------
    for t in targets:
        for k in ks:
            for seed in seeds:
                jobs.append(train("E", t, k, seed, "second"))
                jobs.append(gen("E", f"d_cold_k{k}_s{seed}", t, "test", adir(t, k, seed, "second")))
                run = f"{sm}_{t}_spac_k{k}_s{seed}"
                jobs.append(learn_job("E", run, t, k, seed, ["--tau", tau, "--lam", lam]))
                out = MERGED / f"{sm}_{t}_spac_k{k}_s{seed}"
                jobs.append(grouped_merge_job("E", run, t, out))
                jobs.append(gen("E", f"d_spac_k{k}_s{seed}", t, "test", out))
                run_es = f"{sm}_{t}_es_k{k}_s{seed}"
                jobs.append(learn_job("E", run_es, t, k, seed, ["--solver", "es"]))
                out_es = MERGED / f"{sm}_{t}_es_k{k}_s{seed}"
                jobs.append(grouped_merge_job("E", run_es, t, out_es))
                jobs.append(gen("E", f"d_es_k{k}_s{seed}", t, "test", out_es))

    # ---------------- G: ablasi (k=64) ----------------
    k = 64
    abl = [  # (kode, argumen 23, src_pool, opsi merge)
        ("A1_noprior", ["--tau", "inf", "--lam", lam], "first"),
        ("A3_nokl", ["--tau", tau, "--lam", "0"], "first"),
        ("A4_G1", ["--tau", tau, "--lam", lam, "--groups", "1"], "first"),
        ("A4_G28", ["--tau", tau, "--lam", lam, "--groups", "28"], "first"),
        ("A6_anti", ["--tau", tau, "--lam", lam, "--negate-prior"], "first"),
        ("A7_n1", ["--tau", tau, "--lam", lam, "--n-sources", "1"], "first"),
        ("A7_n2", ["--tau", tau, "--lam", lam, "--n-sources", "2"], "first"),
        ("A7_n3", ["--tau", tau, "--lam", lam, "--n-sources", "3"], "first"),
        ("A9_overlap", ["--tau", tau, "--lam", lam], "all"),
        ("A10_tau0.5", ["--tau", "0.5", "--lam", lam], "first"),
        ("A10_tau2", ["--tau", "2.0", "--lam", lam], "first"),
    ]
    for t in targets:
        for code, extra, sp_ in abl:
            run = f"{sm}_{t}_abl_{code}_k{k}_s42"
            jobs.append(learn_job("G", run, t, k, 42, extra, src_pool=sp_))
            out = MERGED / f"{sm}_{t}_abl_{code}_k{k}_s42"
            jobs.append(grouped_merge_job("G", run, t, out))
            jobs.append(gen("G", f"d_abl_{code}_k{k}_s42", t, "test", out))
        # A5: operador faktor-demi-faktor (naive) dengan bobot global hasil A4_G1
        run1 = f"{sm}_{t}_abl_A4_G1_k{k}_s42"
        out5 = MERGED / f"{sm}_{t}_abl_A5_naive_k{k}_s42"

        def mk5(run1=run1, out5=out5):
            def f():
                w = json.loads((SPAC / run1 / "weights.json").read_text(encoding="utf-8"))
                cmd = [PY, S / "14_merge_adapters.py", "--adapters"] + w["adapters"] + ["--weights"] + \
                      [f"{x:.8f}" for x in w["groups"][0]] + ["--method", "naive_ab", "--out", str(out5)]
                subprocess.run(cmd, check=True)
            return f
        jobs.append(Job(f"merge:{t}:A5_naive", "G", out5 / "adapter_config.json", [SPAC / run1 / "weights.json"], fn=mk5()))
        jobs.append(gen("G", f"d_abl_A5_naive_k{k}_s42", t, "test", out5))
        # A8: warm-start (adapter SPAC terkompres ke peringkat 16 sebagai inisialisasi fine-tuning)
        run0 = f"{sm}_{t}_spac_k{k}_s42"
        outc = MERGED / f"{sm}_{t}_spac_k{k}_s42_c{R}"
        jobs.append(grouped_merge_job("G", run0, t, outc, compress=R))
        jobs.append(train("G", t, k, 42, "second", init="spacwarm", init_adapter=str(outc)))
        jobs.append(gen("G", f"d_abl_A8_warm_k{k}_s42", t, "test", adir(t, k, 42, "second", "spacwarm")))

    # ---------------- N ----------------
    for t in targets:
        jobs.append(Job(f"nllb600:{t}", "N", pdone("nllb600m_zs", t, "test"), [],
                        [PY, S / "19_nllb_baseline.py", "--lang", t, "--tag", "nllb600m_zs"]))
        jobs.append(Job(f"nllb1300:{t}", "N", pdone("nllb1.3b_zs", t, "test"), [],
                        [PY, S / "19_nllb_baseline.py", "--lang", t, "--tag", "nllb1.3b_zs",
                         "--model", "facebook/nllb-200-distilled-1.3B"]))
    return jobs


def hp_summary(model, hp_grid):
    sm = short_model(model)
    rows = []
    for tg, lm in hp_grid:
        vals, init = [], []
        for t in MAIN_LANGS:
            p = SPAC / f"{sm}_{t}_hp_tau{tg}_lam{lm}_k64_s42" / "weights.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                vals.append(d["val_nll"])
                init.append(d["val_nll_initial"])
        rows.append((tg, lm, len(vals), float(np.mean(vals)) if vals else None, float(np.mean(init)) if init else None))
    f4 = lambda x: "-" if x is None else f"{x:.4f}"
    print(f"{'tau':>5} {'lam':>6} {'n_lang':>6} {'val_nll(akhir)':>15} {'val_nll(prior)':>15}")
    for tg, lm, n, v, i0 in rows:
        print(f"{tg:>5} {lm:>6} {n:>6} {f4(v):>15} {f4(i0):>15}")
    full = [r for r in rows if r[2] == len(MAIN_LANGS)]
    if full:
        best = min(full, key=lambda r: r[3])
        print(f"\nTerbaik (rata-rata NLL validasi, {len(MAIN_LANGS)} bahasa): tau={best[0]}, lam={best[1]} -> NLL {best[3]:.4f}")
        print(f"Jalankan tahap E/G dengan: --tau {best[0]} --lam {best[1]}")
    else:
        print("\nBelum ada kombinasi yang selesai untuk semua bahasa.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "run", "hp"])
    ap.add_argument("--stages", default="A,A2,B,C,D,H,E,G,N")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tau", default="1.0")
    ap.add_argument("--lam", default="1.0")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--ks", default="16,64,250")
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--keep-going", action="store_true")
    args = ap.parse_args()
    hp_grid = [(tg, lm) for tg in ("0.5", "1.0", "2.0") for lm in ("0.1", "1.0", "10.0")]
    if args.action == "hp":
        hp_summary(args.model, hp_grid)
        return
    if args.action == "run":
        probs = importlib.import_module("25_check_data").check(verbose=False)
        if probs:
            sys.exit("Pemeriksaan data gagal:\n  " + "\n  ".join(probs))
    seeds = [int(x) for x in args.seeds.split(",")]
    ks = [int(x) for x in args.ks.split(",")]
    stages = set(args.stages.split(","))
    seen, jobs = set(), []
    for j in build_jobs(args.model, args.tau, args.lam, seeds, ks, hp_grid):
        if j.stage in stages and j.jid not in seen:
            seen.add(j.jid)
            jobs.append(j)
    counts = {}
    for j in jobs:
        counts[(j.stage, j.status())] = counts.get((j.stage, j.status()), 0) + 1
    print(f"Model: {args.model} | tau={args.tau} lam={args.lam} seeds={seeds} ks={ks} | total {len(jobs)} pekerjaan")
    for st in sorted(stages):
        print(f"  tahap {st}: " + ", ".join(f"{k}={counts.get((st, k), 0)}" for k in ("DONE", "READY", "BLOCKED")))
    if args.action == "list":
        for j in jobs:
            print(f"[{j.status():7}] {j.stage} {j.jid}")
        return
    n_run = 0
    for j in jobs:
        if j.status() != "READY":
            continue
        if args.max_jobs and n_run >= args.max_jobs:
            break
        print(f"\n=== [{time.strftime('%H:%M:%S')}] {j.stage} {j.jid}")
        t0 = time.time()
        try:
            j.run()
        except subprocess.CalledProcessError as e:
            print(f"GAGAL: {j.jid} (kode {e.returncode})")
            if not args.keep_going:
                sys.exit(1)
            continue
        n_run += 1
        print(f"--- selesai dalam {(time.time() - t0) / 60:.1f} menit")
    print(f"\nSelesai: {n_run} pekerjaan dijalankan.")


if __name__ == "__main__":
    main()

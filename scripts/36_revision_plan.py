"""
36_revision_plan.py  --  eksperimen REVISI (ISRITI 2027), dibangun di atas 13/14/16/23/24.

Metode (--methods), semuanya target k=64 (pool "second"), peringkat 16, seed 42 (+43,44 pada epoch terpilih):
  cold      : target-only (adapter dingin)                      -- baseline, grid epoch {3,5,10,20,30}
  cttu      : CtT-U  = komposisi seragam 4 sumber -> kompres r16 -> fine-tune
  cttl      : CtT-L  = bobot belajar (23_spac_learn) -> kompres r16 -> fine-tune
  cttt      : CtT-T  = TIES -> kompres r16 -> fine-tune         (saran reviewer 3)
  ctts      : CtT-S  = adapter tunggal terbaik (val chrF++) -> SVD r16 -> fine-tune   (reviewer 2: uji skala inisialisasi)
  pooled    : adapter dilatih pada 4 bahasa sumber digabung (1.000 pasangan), dipakai label-free   (reviewer 2: baseline data gabungan)
  pooledft  : pooled -> fine-tune 64 kalimat target (grid epoch)
  joint     : latih dari nol pada 1.000 pasangan sumber + 64 target (3 epoch)
Semua fine-tuning memakai --final-epoch (adapter epoch terakhir) agar jumlah epoch benar-benar yang diuji.
Epoch dipilih per metode pada seed 42 dari chrF++ VALIDASI (makro 5 bahasa); test TIDAK dipakai untuk memilih.

Pemakaian:
  python scripts/36_revision_plan.py list   --methods cold,cttu
  python scripts/36_revision_plan.py run    --methods cold,cttu --keep-going        # tahap latih + generasi VALIDASI
  python scripts/36_revision_plan.py select --methods cold,cttu                     # -> outputs/epoch_selection_rev.json
  python scripts/36_revision_plan.py run    --methods cold,cttu --seeds 42,43,44    # generasi TEST epoch terpilih (+ seed lain)
  python scripts/36_revision_plan.py report --methods cold,cttu --seeds 42,43,44
"""
import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common_ml import MAIN_LANGS, apply_pool, load_jsonl, select_train, short_model, split_path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PY, S = sys.executable, Path(__file__).parent
ADP, MERGED, PRED, SIM, SPAC = (Path("outputs/adapters"), Path("outputs/merged"), Path("outputs/ml_predictions"),
                                Path("outputs/similarity"), Path("outputs/spac"))
SEL = Path("outputs/epoch_selection_rev.json")
PROFILE = "profile_cos_u50_disjoint"
EPOCHS = [3, 5, 10, 20, 30]
R, K = 16, 64
Job = importlib.import_module("18_run_plan").Job
EV = importlib.import_module("17_evaluate_ml")
FT = ("cold", "cttu", "cttl", "cttt", "ctts", "pooledft")
ALL = FT + ("pooled", "joint")


def selection():
    return json.loads(SEL.read_text()) if SEL.exists() else {}


def build_jobs(model, methods, seeds):
    sm, sel, jobs = short_model(model), selection(), []
    A = lambda lang, seed=42: ADP / f"{sm}_{lang}_k250_cold_r16_s{seed}_poolfirst"          # adapter sumber (stage A)
    srcs = lambda t: [s for s in MAIN_LANGS if s != t]
    pd_ = lambda tag, t, sp: PRED / f"{tag}__{t}_{sp}.meta.json"

    def gen(tag, t, sp, adapter):
        return Job(f"gen:{tag}:{t}:{sp}", "K" if sp == "validation" else "T", pd_(tag, t, sp), [Path(adapter) / "adapter_config.json"],
                   [PY, S / "16_generate_ml.py", "--lang", t, "--split", sp, "--tag", tag, "--model", model, "--adapter", adapter])

    def run_dir(m, t, ep, seed):
        return ADP / f"rv_{m}_{t}_k{K}_e{ep}_s{seed}"

    def train(m, t, ep, seed, init=None):
        out = run_dir(m, t, ep, seed)
        cmd = [PY, S / "13_train_lang_adapter.py", "--lang", t, "--train-size", K, "--seed", seed, "--model", model, "--lora-r", R,
               "--pool", "second", "--epochs", ep, "--final-epoch", "--run-name", out.name]
        needs = []
        if init:
            cmd += ["--init-adapter", init, "--init-tag", m]
            needs.append(Path(init) / "adapter_config.json")
        return Job(f"train:{out.name}", "K", out / "adapter_config.json", needs, cmd)

    def merge_job(jid, out, dirs, args, needs=()):
        def f():
            subprocess.run([str(c) for c in [PY, S / "14_merge_adapters.py", "--adapters", *dirs, *args, "--out", out,
                                             "--compress-rank", R]], check=True)
        return Job(jid, "K", Path(out) / "adapter_config.json", [Path(d) / "adapter_config.json" for d in dirs] + list(needs), fn=f)

    def epochs_for(m, seed):
        if seed == 42:
            return EPOCHS
        return [sel[m]] if m in sel else []

    for t in MAIN_LANGS:
        dirs = [A(s) for s in srcs(t)]
        # ---- inisialisasi (independen epoch) ----
        init = {}
        if "cttu" in methods:
            init["cttu"] = MERGED / f"{sm}_{t}_rv_uniform_c{R}"
            jobs.append(merge_job(f"merge:{t}:uniform", init["cttu"], dirs, ["--weights", *["0.25"] * 4, "--method", "weighted"]))
        if "cttt" in methods:
            init["cttt"] = MERGED / f"{sm}_{t}_rv_ties_c{R}"
            jobs.append(merge_job(f"merge:{t}:ties", init["cttt"], dirs, ["--method", "ties"]))
        if "ctts" in methods:
            init["ctts"] = MERGED / f"{sm}_{t}_rv_single_c{R}"

            def mk(t=t, out=init["ctts"]):
                def f():
                    best = max(srcs(t), key=lambda s: EV_score(f"dxfer_{s}", t, "validation"))
                    print(f"[ctts] {t}: sumber tunggal terbaik (chrF++ validasi) = {best}")
                    subprocess.run([str(c) for c in [PY, S / "14_merge_adapters.py", "--adapters", A(best), "--weights", "1.0",
                                    "--method", "weighted", "--compress-rank", R, "--out", out]], check=True)
                return f
            jobs.append(Job(f"merge:{t}:single", "K", init["ctts"] / "adapter_config.json",
                            [pd_(f"dxfer_{s}", t, "validation") for s in srcs(t)] + [A(s) / "adapter_config.json" for s in srcs(t)], fn=mk()))
        if "cttl" in methods:
            run = f"{sm}_{t}_spac_k{K}_s42"
            w = SPAC / run / "weights.json"
            jobs.append(Job(f"learn:{run}", "K", w, [A(s) / "adapter_config.json" for s in srcs(t)] + [SIM / f"{PROFILE}.json"],
                            [PY, S / "23_spac_learn.py", "--lang", t, "--train-size", K, "--pool", "second", "--seed", 42, "--model", model,
                             "--source-pool", "first", "--prior-matrix", SIM / f"{PROFILE}.json", "--run-name", run,
                             "--tau", "1.0", "--lam", "1.0"]))
            init["cttl"] = MERGED / f"{sm}_{t}_spac_k{K}_s42_c{R}"

            def mkl(w=w, out=init["cttl"]):
                def f():
                    d = json.loads(w.read_text(encoding="utf-8"))["adapters"]
                    subprocess.run([str(c) for c in [PY, S / "14_merge_adapters.py", "--adapters", *d, "--group-weights", w,
                                    "--out", out, "--compress-rank", R]], check=True)
                return f
            jobs.append(Job(f"merge:{t}:cttl_init", "K", init["cttl"] / "adapter_config.json", [w], fn=mkl()))
        if {"pooled", "pooledft", "joint"} & set(methods):
            pf, pv, jf = Path(f"data/ml/rv_pooled_{t}_train.jsonl"), Path(f"data/ml/rv_pooled_{t}_validation.jsonl"), Path(f"data/ml/rv_joint_{t}_train.jsonl")

            def mkd(t=t, pf=pf, pv=pv, jf=jf, seed=42):
                def f():
                    pt, vt, jt = [], [], []
                    for s in srcs(t):
                        pt += apply_pool(load_jsonl(split_path(s, "train")), "first")
                        vt += load_jsonl(split_path(s, "validation"))
                    jt = pt + select_train(apply_pool(load_jsonl(split_path(t, "train")), "second"), K, seed)
                    for p, rows in ((pf, pt), (pv, vt), (jf, jt)):
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                return f
            jobs.append(Job(f"data:pooled:{t}", "K", jf, [split_path(s, "train") for s in srcs(t)], fn=mkd()))
            pdir = ADP / f"rv_pooledbase_{t}_s42"
            jobs.append(Job(f"train:{pdir.name}", "K", pdir / "adapter_config.json", [pf, pv],
                            [PY, S / "13_train_lang_adapter.py", "--lang", t, "--train-file", pf, "--val-file", pv, "--seed", 42,
                             "--model", model, "--lora-r", R, "--pool", "all", "--epochs", 3, "--run-name", pdir.name]))
            init["pooledft"] = pdir
            if "pooled" in methods:
                for sp in ("validation", "test"):
                    jobs.append(gen("rv_pooled_s42", t, sp, pdir))
            if "joint" in methods:
                jd = ADP / f"rv_joint_{t}_k{K}_e3_s42"
                jobs.append(Job(f"train:{jd.name}", "K", jd / "adapter_config.json", [jf, pv],
                                [PY, S / "13_train_lang_adapter.py", "--lang", t, "--train-file", jf, "--val-file", pv, "--seed", 42,
                                 "--model", model, "--lora-r", R, "--pool", "all", "--epochs", 3, "--final-epoch", "--run-name", jd.name]))
                for sp in ("validation", "test"):
                    jobs.append(gen("rv_joint_e3_s42", t, sp, jd))
        # ---- fine-tuning + generasi ----
        for m in methods:
            if m not in FT:
                continue
            for seed in seeds:
                for ep in epochs_for(m, seed):
                    jobs.append(train(m, t, ep, seed, str(init[m]) if m != "cold" else None))
                    d = run_dir(m, t, ep, seed)
                    tag = f"rv_{m}_e{ep}_s{seed}"
                    if seed == 42:
                        jobs.append(gen(tag, t, "validation", d))
                    if sel.get(m) == ep:
                        jobs.append(gen(tag, t, "test", d))
    seen, out = set(), []
    for j in jobs:
        if j.jid not in seen:
            seen.add(j.jid)
            out.append(j)
    return out


def EV_score(tag, lang, split):
    rows = EV.read_preds(PRED / f"{tag}__{lang}_{split}.jsonl")
    return EV.metrics([r["hyp"] for r in rows], [r["ref"] for r in rows])["chrf2"]


def macro(tag, split):
    return float(np.mean([EV_score(tag, t, split) for t in MAIN_LANGS]))


def cmd_select(methods):
    sel = selection()
    for m in methods:
        if m not in FT:
            continue
        sc = {}
        for ep in EPOCHS:
            try:
                sc[ep] = macro(f"rv_{m}_e{ep}_s42", "validation")
            except FileNotFoundError:
                pass
        if len(sc) < len(EPOCHS):
            print(f"{m}: validasi belum lengkap ({sorted(sc)}) -> tidak dipilih")
            continue
        best = max(sc, key=sc.get)
        sel[m] = best
        print(f"{m:9}", "  ".join(f"{e}ep={sc[e]:.2f}" for e in EPOCHS), f"-> terpilih {best}")
    SEL.parent.mkdir(parents=True, exist_ok=True)
    SEL.write_text(json.dumps(sel, indent=2))
    print("ditulis", SEL)


def cmd_report(methods, seeds):
    sel = selection()
    for m in methods:
        if m in ("pooled", "joint"):
            tags = {42: f"rv_{m}_s42" if m == "pooled" else "rv_joint_e3_s42"}
        elif m in sel:
            tags = {s: f"rv_{m}_e{sel[m]}_s{s}" for s in seeds}
        else:
            continue
        vals = {}
        for s, tag in tags.items():
            try:
                vals[s] = macro(tag, "test")
            except FileNotFoundError:
                pass
        print(f"{m:9} epoch={sel.get(m, '-')}  test chrF++ makro per seed:", {k: round(v, 2) for k, v in vals.items()},
              "rata-rata", round(float(np.mean(list(vals.values()))), 2) if vals else "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "run", "select", "report"])
    ap.add_argument("--methods", default="cold,cttu")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--keep-going", action="store_true")
    a = ap.parse_args()
    methods = a.methods.split(",")
    bad = [m for m in methods if m not in ALL]
    if bad:
        sys.exit(f"metode tidak dikenal: {bad}; pilih dari {ALL}")
    seeds = [int(x) for x in a.seeds.split(",")]
    if a.action == "select":
        return cmd_select(methods)
    if a.action == "report":
        return cmd_report(methods, seeds)
    jobs = build_jobs(a.model, methods, seeds)
    c = {}
    for j in jobs:
        c[j.status()] = c.get(j.status(), 0) + 1
    print(f"total {len(jobs)} pekerjaan:", c)
    if a.action == "list":
        for j in jobs:
            print(f"[{j.status():7}] {j.stage} {j.jid}")
        return
    done = 0
    for j in jobs:
        if j.status() != "READY":
            continue
        if a.max_jobs and done >= a.max_jobs:
            break
        print(f"\n=== [{time.strftime('%H:%M:%S')}] {j.stage} {j.jid}")
        t0 = time.time()
        try:
            j.run()
        except Exception as e:  # noqa: BLE001
            print(f"GAGAL {j.jid}: {e}")
            if not a.keep_going:
                raise
            continue
        print(f"--- selesai dalam {(time.time() - t0) / 60:.1f} menit")
        done += 1
    print(f"\nSelesai: {done} pekerjaan dijalankan.")


if __name__ == "__main__":
    main()

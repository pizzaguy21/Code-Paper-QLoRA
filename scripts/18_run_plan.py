"""
FASE 5-H: Orkestrator eksperimen SimMerge. Menyusun SEMUA pekerjaan, melewati yang sudah selesai (aman diputus
dan dilanjutkan), dan menjalankan secara berurutan.

Tahap:
  A  latih adapter dingin k=500 untuk 5 bahasa target + Indonesia (sumber)                  [GPU]
  B  evaluasi: zero-shot model dasar, in-language, matriks transfer sumber->target (test+validation)  [GPU]
  C  kemiripan: leksikal (CPU), kosinus adapter (CPU), CKA (GPU)
  D  merging zero-shot (uniform / SimMerge / naive A-B / TIES; ablasi tau, jumlah sumber) + evaluasi  [GPU]
  E  few-shot k in {50,100,250}: cold vs warm-start(uniform) vs warm-start(SimMerge), 3 seed pada k=100   [GPU]
  F  kontrol kalimat-lepas (sumber dilatih pada train[250:500], target few-shot dari train[0:250])         [GPU]
  N  baseline NLLB-200 zero-shot                                                                            [GPU]

Pemakaian (dari akar proyek, venv aktif):
  python scripts/18_run_plan.py list  --stages A,B,D          # lihat daftar & status (tanpa menjalankan)
  python scripts/18_run_plan.py run   --stages A              # jalankan tahap A
  python scripts/18_run_plan.py run   --stages B,C,D --max-jobs 20
  python scripts/18_run_plan.py run   --stages A,B,C,D --model Qwen/Qwen2.5-0.5B-Instruct   # ablasi ukuran model
Pekerjaan yang prasyaratnya belum ada ditandai BLOCKED dan dilewati (jalankan tahap sebelumnya dulu).
Estimasi waktu BELUM diukur: jalankan `--max-jobs 1` pada tahap A dan B dulu, lihat waktu nyata di log.
"""
import argparse
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path

from common_ml import EXTRA_SOURCE, MAIN_LANGS, adapter_name, short_model

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PY = sys.executable
S = Path(__file__).parent
ADP, MERGED, PRED, SIM = Path("outputs/adapters"), Path("outputs/merged"), Path("outputs/ml_predictions"), Path("outputs/similarity")
SEED = 42
R = 16
SIM_MOD = importlib.import_module("15_similarity")


class Job:
    def __init__(self, jid, stage, done, needs=(), cmd=None, fn=None):
        self.jid, self.stage, self.done, self.needs, self.cmd, self.fn = jid, stage, Path(done), [Path(n) for n in needs], cmd, fn

    def status(self):
        if self.done.exists():
            return "DONE"
        return "READY" if all(n.exists() for n in self.needs) else "BLOCKED"

    def run(self):
        if self.cmd:
            subprocess.run([str(c) for c in self.cmd], check=True)
        else:
            self.fn()


def build_jobs(model, ks=(50, 100, 250)):
    sm = short_model(model)
    jobs = []
    targets, sources_all = MAIN_LANGS, MAIN_LANGS + EXTRA_SOURCE

    def adir(lang, k=500, init="cold", seed=SEED, pool="all"):
        return ADP / adapter_name(model, lang, k, init, seed, R, pool)

    def pdone(tag, lang, split):
        return PRED / f"{tag}__{lang}_{split}.meta.json"

    def gen(stage, tag, lang, split, adapter=None, needs=()):
        cmd = [PY, S / "16_generate_ml.py", "--lang", lang, "--split", split, "--tag", tag, "--model", model]
        nd = list(needs)
        if adapter:
            cmd += ["--adapter", adapter]
            nd.append(Path(adapter) / "adapter_config.json")
        return Job(f"gen:{tag}:{lang}:{split}", stage, pdone(tag, lang, split), nd, cmd)

    def train(stage, lang, k, init, seed, pool="all", init_adapter=None):
        cmd = [PY, S / "13_train_lang_adapter.py", "--lang", lang, "--train-size", k, "--seed", seed,
               "--model", model, "--lora-r", R, "--pool", pool]
        needs = []
        if init_adapter:
            cmd += ["--init-adapter", init_adapter, "--init-tag", init]
            needs.append(Path(init_adapter) / "adapter_config.json")
        return Job(f"train:{lang}:k{k}:{init}:s{seed}:{pool}", stage,
                   adir(lang, k, init if init_adapter else "cold", seed, pool) / "adapter_config.json", needs, cmd)

    # ---------------- A: adapter dingin sumber/target ----------------
    for l in sources_all:
        jobs.append(train("A", l, 500, "cold", SEED))

    # ---------------- B: baseline & matriks transfer ----------------
    for t in targets:
        for sp in ("test", "validation"):
            jobs.append(gen("B", f"zs_{sm}", t, sp))
            jobs.append(gen("B", f"inlang_cold_k500_s{SEED}", t, sp, adir(t)))
            for s in sources_all:
                if s != t:
                    jobs.append(gen("B", f"xfer_{s}", t, sp, adir(s)))

    # ---------------- C: kemiripan ----------------
    jobs.append(Job("sim:lexical", "C", SIM / "lexical_chrf.json", [], [PY, S / "15_similarity.py", "lexical"]))
    jobs.append(Job("sim:adapter", "C", SIM / "adapter_cos.json", [adir(s) / "adapter_config.json" for s in sources_all],
                    [PY, S / "15_similarity.py", "adapter", "--adapters"] + [f"{s}={adir(s)}" for s in sources_all]))
    jobs.append(Job("sim:cka", "C", SIM / "cka_base.json", [], [PY, S / "15_similarity.py", "cka", "--model", model]))

    # ---------------- D: merging zero-shot ----------------
    def merge_fn(out, srcs, method, matrix=None, tau="1.0", target=None, compress=0, pool="all", negate=False):
        def f():
            if matrix:
                d = json.loads((SIM / f"{matrix}.json").read_text(encoding="utf-8"))
                idx = {l: i for i, l in enumerate(d["langs"])}
                sig = [(-1 if negate else 1) * d["matrix"][idx[target]][idx[s]] for s in srcs]
                w = SIM_MOD.sim_weights(sig, float("inf") if tau == "inf" else float(tau))
            else:
                w = [1.0 / len(srcs)] * len(srcs)
            cmd = [PY, S / "14_merge_adapters.py", "--adapters"] + [str(adir(s, 500 if pool == "all" else 250, pool=pool)) for s in srcs]
            cmd += ["--weights"] + [f"{x:.8f}" for x in w] + ["--method", method, "--out", str(out)]
            if compress:
                cmd += ["--compress-rank", str(compress)]
            subprocess.run(cmd, check=True)
        return f

    d_variants = [  # (tag, method, matrix, tau, include_indonesian)
        ("uniform4", "weighted", None, "1.0", False),
        ("simchrf_t1", "weighted", "lexical_chrf", "1.0", False),
        ("simchrf_t0.25", "weighted", "lexical_chrf", "0.25", False),
        ("simchrf_t2", "weighted", "lexical_chrf", "2.0", False),
        ("simcka_t1", "weighted", "cka_base", "1.0", False),
        ("naive4", "naive_ab", None, "1.0", False),
        ("ties4", "ties", None, "1.0", False),
        ("antisim_t1", "weighted", "lexical_chrf", "1.0", False),   # kontrol: bobot dari kemiripan TERBALIK (-sigma)
        ("uniform5", "weighted", None, "1.0", True),
        ("simchrf5_t1", "weighted", "lexical_chrf", "1.0", True),
    ]
    out_r = MERGED / f"{sm}_random4_s{SEED}"
    jobs.append(Job("merge:random4", "D", out_r / "adapter_config.json", [adir("javanese") / "adapter_config.json"],
                    [PY, S / "22_random_adapter.py", "--template", adir("javanese"), "--n", 4, "--seed", SEED, "--out", out_r]))
    for t in targets:
        jobs.append(gen("D", "zsmerge_random4", t, "test", str(out_r)))
    for t in targets:
        for tag, method, matrix, tau, with_ind in d_variants:
            srcs = [s for s in targets if s != t] + (EXTRA_SOURCE if with_ind else [])
            out = MERGED / f"{sm}_{t}_{tag}"
            needs = [adir(s) / "adapter_config.json" for s in srcs] + ([SIM / f"{matrix}.json"] if matrix else [])
            jobs.append(Job(f"merge:{t}:{tag}", "D", out / "adapter_config.json", needs, fn=merge_fn(out, srcs, method, matrix, tau, t, negate=tag.startswith("antisim"))))
            # validation dipakai untuk MEMILIH tau/ukuran kemiripan (bukan test): semua varian SimMerge + uniform
            for sp in ("test", "validation") if (tag.startswith("sim") or tag == "uniform4") else ("test",):
                jobs.append(gen("D", f"zsmerge_{tag}", t, sp, str(out)))

    # ---------------- E: few-shot dingin vs warm-start ----------------
    conds = [("warmuniform", None, "1.0"), ("warmsim", "lexical_chrf", "1.0")]
    out_wr = MERGED / f"{sm}_warmrand_c{R}"          # kontrol regularisasi: warm-start dari adapter ACAK (k=100 saja)
    jobs.append(Job("merge:warmrand", "E", out_wr / "adapter_config.json", [adir("javanese") / "adapter_config.json"],
                    [PY, S / "22_random_adapter.py", "--template", adir("javanese"), "--n", 4, "--seed", SEED,
                     "--compress-rank", R, "--out", out_wr]))
    for t in targets:
        for seed in (42, 43, 44):
            jobs.append(train("E", t, 100, "warmrand", seed, init_adapter=str(out_wr)))
            jobs.append(gen("E", f"fs_warmrand_k100_s{seed}", t, "test", str(adir(t, 100, "warmrand", seed))))
    for t in targets:
        srcs = [s for s in targets if s != t]
        wdirs = {}
        for init, matrix, tau in conds:
            out = MERGED / f"{sm}_{t}_{init}_c{R}"
            wdirs[init] = out
            needs = [adir(s) / "adapter_config.json" for s in srcs] + ([SIM / f"{matrix}.json"] if matrix else [])
            jobs.append(Job(f"merge:{t}:{init}", "E", out / "adapter_config.json", needs,
                            fn=merge_fn(out, srcs, "weighted", matrix, tau, t, compress=R)))
        for k in ks:
            for seed in ((42, 43, 44) if k == 100 else (42,)):
                jobs.append(train("E", t, k, "cold", seed))
                jobs.append(gen("E", f"fs_cold_k{k}_s{seed}", t, "test", str(adir(t, k, "cold", seed))))
                for init, _, _ in conds:
                    jobs.append(train("E", t, k, init, seed, init_adapter=str(wdirs[init])))
                    jobs.append(gen("E", f"fs_{init}_k{k}_s{seed}", t, "test", str(adir(t, k, init, seed))))

    # ---------------- F: kontrol kalimat-lepas ----------------
    for l in sources_all:
        jobs.append(train("F", l, 250, "cold", SEED, pool="second"))
    for t in targets:
        srcs = [s for s in targets if s != t]
        for init, matrix, tau in conds:
            out = MERGED / f"{sm}_{t}_{init}_c{R}_poolsecond"
            needs = [adir(s, 250, pool="second") / "adapter_config.json" for s in srcs] + ([SIM / f"{matrix}.json"] if matrix else [])
            jobs.append(Job(f"merge:{t}:{init}:disjoint", "F", out / "adapter_config.json", needs,
                            fn=merge_fn(out, srcs, "weighted", matrix, tau, t, compress=R, pool="second")))
            jobs.append(train("F", t, 100, init, SEED, pool="first", init_adapter=str(out)))
            jobs.append(gen("F", f"disj_{init}_k100_s{SEED}", t, "test", str(adir(t, 100, init, SEED, "first"))))
        jobs.append(train("F", t, 100, "cold", SEED, pool="first"))
        jobs.append(gen("F", f"disj_cold_k100_s{SEED}", t, "test", str(adir(t, 100, "cold", SEED, "first"))))

    # ---------------- N: NLLB ----------------
    for t in targets:
        jobs.append(Job(f"nllb:{t}", "N", pdone("nllb600m_zs", t, "test"), [],
                        [PY, S / "19_nllb_baseline.py", "--lang", t, "--tag", "nllb600m_zs"]))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["list", "run"])
    ap.add_argument("--stages", default="A,B,C,D,E,F,N")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--max-jobs", type=int, default=0, help="batasi jumlah pekerjaan yang dijalankan (0 = semua)")
    ap.add_argument("--keep-going", action="store_true", help="lanjut ke pekerjaan berikutnya jika ada yang gagal")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    jobs = [j for j in build_jobs(args.model) if j.stage in stages]
    seen, uniq = set(), []
    for j in jobs:                      # pekerjaan identik (mis. latih dingin yang sama) hanya sekali
        if j.jid not in seen:
            seen.add(j.jid)
            uniq.append(j)
    jobs = uniq

    counts = {}
    for j in jobs:
        counts[(j.stage, j.status())] = counts.get((j.stage, j.status()), 0) + 1
    print(f"Model: {args.model} | total {len(jobs)} pekerjaan")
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

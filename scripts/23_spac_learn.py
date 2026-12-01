"""
FASE 6-A (SPAC): Mempelajari bobot komposisi adapter sumber untuk SATU bahasa target dengan beberapa kalimat berlabel.

Metode (lihat paper, Sect. 4):
  * Model dasar 4-bit BEKU; adapter sumber (hasil 13_train_lang_adapter.py) BEKU.
  * Keluaran lapisan i yang dimodulasi:  h = W x + sum_s w_{s,g(i)} * c_s * B_s (A_s x)      (komposisi EKSAK, tanpa suku silang)
    g(i) = kelompok lapisan (G kelompok, bawah -> atas), w_g = softmax(z_g).
  * Prior pi dari kemiripan bahasa (15_similarity.py profile/lexical + sim_weights); z_g diinisialisasi log(pi).
  * Objektif (Eq. 5 paper):  J(z) = NLL_rata-rata-per-kalimat(D_t^(k)) + (lam/G) * sum_g KL(w_g || pi)
  * Solver:  adam (SPAC, gradien)  |  es (gaya LoraHub: pencarian tanpa gradien, G=1, tanpa KL)
  * k = 0  -> tidak ada pembelajaran: bobot = prior (keluaran tetap ditulis).
Hanya |S| x G skalar yang dilatih. Evaluasi terjemahan TIDAK dilakukan di sini: bobot ditulis ke weights.json,
lalu 14_merge_adapters.py --group-weights membentuk adapter gabungan eksak, dan 16_generate_ml.py yang sama dengan
semua kondisi lain menghasilkan terjemahan (jadi semua sistem lewat jalur generate yang identik).

Pemakaian (PowerShell, venv aktif, dari akar proyek; butuh GPU):
  python scripts/23_spac_learn.py --lang javanese --smoke                        # tes cepat (4 kalimat, 3 langkah)
  python scripts/23_spac_learn.py --lang javanese --train-size 64 --pool second \\
        --prior-matrix outputs/similarity/profile_cos_u50_disjoint.json --tau 1.0 --groups 3 --lam 1.0
  python scripts/23_spac_learn.py --lang javanese --train-size 64 --solver es    # baseline gaya LoraHub
  python scripts/14_merge_adapters.py --adapters <dir sumber...> --group-weights <weights.json> --out outputs/merged/<nama>
Keluaran: outputs/spac/<run>/weights.json  (bobot per kelompok + prior + riwayat + NLL validasi)
"""
import argparse
import importlib
import json
import math
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common_ml import (MAIN_LANGS, adapter_name, apply_pool, load_jsonl, select_train, short_model,
                       split_path, user_message)
from lora_io import Adapter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SIM = importlib.import_module("15_similarity")
SPAC_ROOT = Path("outputs/spac")
ADAPTER_ROOT = Path("outputs/adapters")
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--lang", required=True, choices=MAIN_LANGS, help="bahasa TARGET")
    ap.add_argument("--sources", nargs="+", default=None, help="bahasa sumber (default: 4 bahasa utama lain)")
    ap.add_argument("--source-pool", default="first", choices=["all", "first", "second"],
                    help="pool latih adapter sumber: first (250 kalimat pertama; protokol saling-lepas, default) | all (500, k500)")
    ap.add_argument("--adapters", nargs="+", default=None, help="timpa: folder adapter sumber (urutan = --sources)")
    ap.add_argument("--train-size", type=int, default=64, help="k kalimat berlabel target (0 = hanya prior)")
    ap.add_argument("--pool", default="second", choices=["all", "first", "second"], help="pool asal k kalimat target")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prior-matrix", default="outputs/similarity/profile_cos_u50_disjoint.json")
    ap.add_argument("--tau", default="1.0", help="suhu prior; 'inf' = seragam")
    ap.add_argument("--negate-prior", action="store_true", help="kontrol: prior dari kemiripan TERBALIK (-sigma)")
    ap.add_argument("--init", default="prior", choices=["prior", "uniform"], help="inisialisasi z (uniform = ablasi A1)")
    ap.add_argument("--n-sources", type=int, default=0, help="pakai hanya N sumber terdekat menurut prior (0 = semua; ablasi A7)")
    ap.add_argument("--groups", type=int, default=3, help="G kelompok lapisan (1 = bobot global)")
    ap.add_argument("--lam", type=float, default=1.0, help="bobot regularisasi KL ke prior (0 = ablasi A3)")
    ap.add_argument("--solver", default="adam", choices=["adam", "es"])
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4, help="turunkan ke 2 / --max-length 256 bila OOM (6 GB)")
    ap.add_argument("--es-pop", type=int, default=8)
    ap.add_argument("--es-gens", type=int, default=30)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--holdout-frac", type=float, default=0.2, help="porsi k untuk pemantauan (hanya jika k >= 50)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


# ----------------------------------------------------------------------------- prior & bobot
def compute_prior(args, sources):
    d = json.loads(Path(args.prior_matrix).read_text(encoding="utf-8"))
    idx = {l: i for i, l in enumerate(d["langs"])}
    M = np.array(d["matrix"])
    sigma = [(-1.0 if args.negate_prior else 1.0) * M[idx[args.lang], idx[s]] for s in sources]
    tau = float("inf") if args.tau in ("inf", "uniform") else float(args.tau)
    return np.asarray(SIM.sim_weights(sigma, tau), dtype=np.float64), sigma


def kl(w, pi):
    w = np.clip(w, 1e-12, 1.0)
    return float((w * (np.log(w) - np.log(np.clip(pi, 1e-12, 1.0)))).sum())


# ----------------------------------------------------------------------------- komposisi di dalam model (torch)
def build_composed_model(model, adapters, groups, shared_logits, torch, nn):
    """Ganti setiap Linear target dengan ComposedLoRA yang memegang A_s, B_s (beku) dan membaca bobot dari
    `shared_logits` (Parameter (G, S)). Mengembalikan jumlah modul yang diganti."""

    class ComposedLoRA(nn.Module):
        def __init__(self, base, As, Bs, scales, group):
            super().__init__()
            self.base, self.group, self.S = base, group, len(As)
            for s, (A, B) in enumerate(zip(As, Bs)):
                self.register_buffer(f"A{s}", A, persistent=False)
                self.register_buffer(f"B{s}", B, persistent=False)
            self.scales = list(scales)

        def forward(self, x):
            out = self.base(x)
            w = torch.softmax(shared_logits[self.group].float(), dim=-1).to(x.dtype)
            extra = 0
            for s in range(self.S):
                A, B = getattr(self, f"A{s}"), getattr(self, f"B{s}")
                extra = extra + (w[s] * self.scales[s]) * ((x @ A.t()) @ B.t())
            return out + extra

    name_to_mod = dict(model.named_modules())
    n_layers = 1 + max(int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in name_to_mod if re.search(r"layers\.(\d+)\.", n))
    n_rep = 0
    for prefix in adapters[0].modules:
        name = prefix[len("base_model.model."):] if prefix.startswith("base_model.model.") else prefix
        if name not in name_to_mod:
            sys.exit(f"Modul {name} (dari adapter) tidak ditemukan di model dasar.")
        li = int(re.search(r"layers\.(\d+)\.", name).group(1))
        g = min(groups - 1, (li * groups) // n_layers)
        base = name_to_mod[name]
        dev = next(base.parameters()).device if any(True for _ in base.parameters()) else "cuda"
        As = [torch.tensor(a.modules[prefix]["A"]).to(dev, torch.float16) for a in adapters]
        Bs = [torch.tensor(a.modules[prefix]["B"]).to(dev, torch.float16) for a in adapters]
        parent_name, child = name.rsplit(".", 1)
        setattr(name_to_mod[parent_name], child, ComposedLoRA(base, As, Bs, [a.scale for a in adapters], g))
        n_rep += 1
    return n_rep, n_layers


def tokenize_rows(tok, rows, max_length):
    """Prompt = template chat Qwen + instruksi (identik dengan 16_generate_ml.py); label hanya pada terjemahan + EOS."""
    items = []
    for r in rows:
        prompt = tok.apply_chat_template([{"role": "user", "content": user_message(r["instruction"], r["input"])}],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        c_ids = tok(r["output"] + tok.eos_token, add_special_tokens=False).input_ids
        ids = (p_ids + c_ids)[:max_length]
        labels = ([-100] * len(p_ids) + c_ids)[:max_length]
        items.append((ids, labels))
    return items


def make_batch(items, pad_id, torch, device):
    L = max(len(i) for i, _ in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for j, (i, l) in enumerate(items):
        ids[j, :len(i)] = torch.tensor(i)
        lab[j, :len(l)] = torch.tensor(l)
        att[j, :len(i)] = 1
    return ids.to(device), lab.to(device), att.to(device)


def seq_nll(model, batch, torch):
    """NLL rata-rata per token untuk tiap kalimat (Eq. 2), vektor (B,). Hemat memori: lm_head hanya dihitung
    pada posisi terjemahan (bukan seluruh prompt x kosakata 152k)."""
    ids, lab, att = batch
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
    tgt = lab[:, 1:]
    m = tgt != -100
    logits = model.lm_head(h[m]).float()
    ce = torch.nn.functional.cross_entropy(logits, tgt[m], reduction="none")
    seq_idx = torch.arange(ids.size(0), device=ids.device).unsqueeze(1).expand_as(tgt)[m]
    tot = torch.zeros(ids.size(0), device=ids.device).index_add(0, seq_idx, ce)
    return tot / m.sum(1).clamp(min=1)


def main():
    args = parse_args()
    sources = args.sources or [l for l in MAIN_LANGS if l != args.lang]
    if args.lang in sources:
        sys.exit("Bahasa target tidak boleh ada di daftar sumber (protokol leave-one-language-out).")
    k_src = 500 if args.source_pool == "all" else 250
    if args.adapters:
        dirs = [Path(p) for p in args.adapters]
        if len(dirs) != len(sources):
            sys.exit("--adapters harus sama panjang dengan --sources.")
    else:
        dirs = [ADAPTER_ROOT / adapter_name(args.model, s, k_src, "cold", 42, 16, args.source_pool) for s in sources]
    for d in dirs:
        if not (d / "adapter_config.json").exists():
            sys.exit(f"Adapter sumber tidak ada: {d}  (latih dulu dengan 13_train_lang_adapter.py).")

    prior, sigma = compute_prior(args, sources)
    if args.n_sources:
        keep = sorted(np.argsort(-np.asarray(sigma))[:args.n_sources])
        sources, dirs, sigma = [sources[i] for i in keep], [dirs[i] for i in keep], [sigma[i] for i in keep]
        prior = prior[keep] / prior[keep].sum()
    if args.solver == "es":
        args.init = "uniform"                    # baseline gaya LoraHub tidak memakai prior kemiripan
    S, G = len(sources), (1 if args.solver == "es" else args.groups)
    lam = 0.0 if args.solver == "es" else args.lam
    k = args.train_size
    name = args.run_name or (f"{short_model(args.model)}_{args.lang}_{args.solver}_k{k}_{args.pool}_G{G}_lam{lam:g}"
                             f"_tau{args.tau}_{args.init}{'_neg' if args.negate_prior else ''}"
                             f"{'_n' + str(S) if args.n_sources else ''}_src{args.source_pool}_s{args.seed}")
    if args.smoke:
        name = "smoke_" + name
    out_dir = SPAC_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {name}\n  sumber: {sources}\n  prior : {np.round(prior, 4).tolist()} (sigma {np.round(sigma, 3).tolist()})")

    def write(weights, history, extra):
        rec = {"run": name, "target": args.lang, "sources": sources, "adapters": [str(d) for d in dirs],
               "prior": prior.tolist(), "sigma": [float(x) for x in sigma], "groups": np.asarray(weights).tolist(),
               "G": G, "k": k, "lam": lam, "tau": args.tau, "solver": args.solver, "init": args.init, "seed": args.seed,
               "history": history, "created_utc": datetime.now(timezone.utc).isoformat(), "args": vars(args), **extra}
        (out_dir / "weights.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"[OK] bobot -> {out_dir / 'weights.json'}")

    if k == 0:                                   # hanya prior: tidak perlu GPU
        write(np.tile(prior, (G, 1)), [], {"val_nll": None, "note": "k=0: bobot = prior"})
        return

    # --------- data ---------
    rows = select_train(apply_pool(load_jsonl(split_path(args.lang, "train")), args.pool), k, args.seed)
    val_rows = load_jsonl(split_path(args.lang, "validation"))
    if args.smoke:
        rows, val_rows, args.steps, args.es_gens = rows[:4], val_rows[:4], 3, 2
    n_hold = int(round(len(rows) * args.holdout_frac)) if len(rows) >= 50 else 0
    hold_rows, fit_rows = (rows[:n_hold], rows[n_hold:]) if n_hold else ([], rows)
    print(f"  k={len(rows)} (latih {len(fit_rows)}, pantau {len(hold_rows)}) | validasi {len(val_rows)} kalimat")

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    if not torch.cuda.is_available():
        sys.exit("CUDA tidak tersedia. Jalankan scripts/00_check_env.py dan perbaiki dulu.")
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map={"": 0}, dtype=torch.float16, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    adapters = [Adapter(d) for d in dirs]
    pi_t = torch.tensor(prior, dtype=torch.float32, device="cuda")
    z0 = torch.log(pi_t) if args.init == "prior" else torch.zeros(S, device="cuda")
    z = nn.Parameter(z0.unsqueeze(0).repeat(G, 1).contiguous())
    n_rep, n_layers = build_composed_model(model, adapters, G, z, torch, nn)
    model.eval()                                 # tanpa dropout; hanya z yang punya gradien
    print(f"  {n_rep} modul diganti | {n_layers} lapisan | {G} kelompok | VRAM {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    fit_items = tokenize_rows(tok, fit_rows, args.max_length)
    hold_items = tokenize_rows(tok, hold_rows, args.max_length) if hold_rows else []
    val_items = tokenize_rows(tok, val_rows, args.max_length)

    def mean_nll(items, bs=8):
        tot, n = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(items), bs):
                v = seq_nll(model, make_batch(items[i:i + bs], tok.pad_token_id, torch, "cuda"), torch)
                tot += float(v.sum()); n += len(v)
        return tot / max(n, 1)

    def weights_now():
        return torch.softmax(z.detach().float(), dim=-1).cpu().numpy()

    history, t0 = [], time.time()
    prior_val = mean_nll(val_items)
    print(f"  NLL validasi pada bobot awal: {prior_val:.4f}")
    rng = random.Random(args.seed)
    best_w, best_score = weights_now(), math.inf

    if args.solver == "adam":
        opt = torch.optim.Adam([z], lr=args.lr)
        scaler = torch.amp.GradScaler("cuda")
        for step in range(1, args.steps + 1):
            batch_items = rng.sample(fit_items, min(args.batch_size, len(fit_items)))
            batch = make_batch(batch_items, tok.pad_token_id, torch, "cuda")
            with torch.enable_grad():
                nll = seq_nll(model, batch, torch).mean()
                w = torch.softmax(z.float(), dim=-1)
                klv = (w * (torch.log(w.clamp_min(1e-12)) - torch.log(pi_t.clamp_min(1e-12)))).sum(-1).mean()
                loss = nll + lam * klv
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            rec = {"step": step, "nll": float(nll), "kl": float(klv), "loss": float(loss)}
            if hold_items and (step % 5 == 0 or step == args.steps):
                rec["hold_nll"] = mean_nll(hold_items)
                score = rec["hold_nll"] + lam * float(klv)
                if score < best_score:
                    best_score, best_w = score, weights_now()
            history.append(rec)
            if step % 5 == 0 or step == 1:
                print(f"  [step {step}/{args.steps}] nll {rec['nll']:.4f} kl {rec['kl']:.4f} "
                      f"{'hold ' + format(rec.get('hold_nll', float('nan')), '.4f') if 'hold_nll' in rec else ''} | {time.time() - t0:.0f}s")
        final_w = best_w if hold_items else weights_now()
    else:                                        # es: gaya LoraHub (pencarian tanpa gradien, bobot global, tanpa KL)
        mean, sigma_es = z0.cpu().numpy().copy(), 0.5
        def f_eval(vec):
            with torch.no_grad():
                z.copy_(torch.tensor(vec, dtype=torch.float32, device="cuda").unsqueeze(0))
                bi = rng.sample(fit_items, min(args.batch_size * 4, len(fit_items)))
                return float(seq_nll(model, make_batch(bi, tok.pad_token_id, torch, "cuda"), torch).mean())
        best_vec, best_f = mean.copy(), f_eval(mean)
        for gen in range(1, args.es_gens + 1):
            cand = [mean + sigma_es * np.random.default_rng(args.seed * 1000 + gen * 17 + i).standard_normal(S) for i in range(args.es_pop)]
            fs = [f_eval(c) for c in cand]
            order = np.argsort(fs)[:max(2, args.es_pop // 2)]
            mean = np.mean([cand[i] for i in order], axis=0)
            sigma_es *= 0.93
            if fs[order[0]] < best_f:
                best_f, best_vec = fs[order[0]], cand[order[0]].copy()
            history.append({"gen": gen, "best_f": best_f, "sigma": sigma_es})
            if gen % 5 == 0 or gen == 1:
                print(f"  [gen {gen}/{args.es_gens}] best {best_f:.4f} sigma {sigma_es:.3f} | {time.time() - t0:.0f}s")
        with torch.no_grad():
            z.copy_(torch.tensor(best_vec, dtype=torch.float32, device="cuda").unsqueeze(0))
        final_w = weights_now()

    with torch.no_grad():
        z.copy_(torch.log(torch.tensor(final_w, dtype=torch.float32, device="cuda").clamp_min(1e-12)))
    final_val = mean_nll(val_items)
    print(f"  NLL validasi: awal {prior_val:.4f} -> akhir {final_val:.4f}\n  bobot akhir (kelompok x sumber):\n{np.round(final_w, 4)}")
    write(final_w, history, {"val_nll_initial": prior_val, "val_nll": final_val, "kl_to_prior": [kl(w, prior) for w in final_w],
                              "train_seconds": round(time.time() - t0, 1),
                              "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
                              "env": {"python": platform.python_version(), "torch": torch.__version__,
                                      "gpu": torch.cuda.get_device_name(0)}})


if __name__ == "__main__":
    main()

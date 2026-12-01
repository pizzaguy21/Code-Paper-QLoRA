"""
FASE 5-C: Menggabungkan adapter LoRA/QLoRA beberapa bahasa sumber menjadi SATU adapter untuk bahasa target.

Metode (--method):
  weighted : SimMerge / uniform.  Delta W_t = sum_s w_s * Delta W_s dalam RUANG PERKALIAN, dibentuk EKSAK dengan
             penyambungan (concatenation):  Delta W = [w_1 c_1 B_1 | ... | w_S c_S B_S] . [A_1; ...; A_S]
             (c_s = alpha_s/r_s). Hasilnya adapter berperingkat R = sum_s r_s tanpa galat pendekatan.
  naive_ab : MEMBANDINGKAN saja. Merata-ratakan A dan B secara terpisah (sum w_s A_s, sum w_s B_s);
             hasil kali mengandung suku silang w_i w_j B_i A_j sehingga BUKAN rata-rata Delta W.
  ties     : TIES-Merging (Yadav dkk., 2023) pada Delta W padat: trim (simpan top-density per sumber),
             pilih tanda (elect), rata-rata disjoint; lalu kompres ke peringkat R dengan SVD acak.
  weighted + --group-weights FILE.json : bobot BERBEDA per kelompok lapisan (SPAC, G kelompok). FILE = {"groups": [[w_1..w_S], ...]}
             dengan G baris (kelompok lapisan bawah -> atas) dan S kolom (urutan sama dengan --adapters); lapisan i
             masuk kelompok min(G-1, floor(i*G/L)) dengan L = jumlah lapisan (diambil dari nama modul).
Opsi --compress-rank N: kompres adapter hasil ke peringkat N dengan aproksimasi terbaik (Eckart-Young),
dihitung lewat QR + SVD matriks kecil (R x R) tanpa membentuk Delta W padat. Dipakai untuk warm-start
(--compress-rank 16) agar kapasitas adapter sama dengan adapter dingin (cold-start) r=16.

Pemakaian:
  python scripts/14_merge_adapters.py --adapters A B C D --weights 0.4 0.3 0.2 0.1 --method weighted \
      --out outputs/merged/jv_simmerge --compress-rank 16
  python scripts/14_merge_adapters.py --adapters A B C D --method weighted --out outputs/merged/jv_uniform
Keluaran: folder adapter PEFT (adapter_model.safetensors, adapter_config.json, merge_meta.json).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from lora_io import Adapter, save_adapter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ----------------------------------------------------------------------------- inti aljabar
def merge_concat(adapters, weights):
    """Penggabungan eksak dalam ruang perkalian (lihat docstring). Mengembalikan {prefix: {'A','B'}}, R."""
    out = {}
    for p in adapters[0].modules:
        A = np.concatenate([a.modules[p]["A"] for a in adapters], axis=0)
        B = np.concatenate([w * a.scale * a.modules[p]["B"] for a, w in zip(adapters, weights)], axis=1)
        out[p] = {"A": A, "B": B}
    return out, sum(a.r for a in adapters)


def layer_index(prefix):
    m = re.search(r"\.layers\.(\d+)\.", prefix)
    return int(m.group(1)) if m else None


def group_of(layer, n_layers, n_groups):
    return min(n_groups - 1, (layer * n_groups) // n_layers)


def merge_concat_grouped(adapters, group_weights):
    """Seperti merge_concat, tetapi bobot bergantung pada kelompok lapisan. group_weights: array (G, S), baris dinormalkan."""
    gw = np.asarray(group_weights, dtype=np.float64)
    gw = gw / gw.sum(axis=1, keepdims=True)
    G = gw.shape[0]
    idx = {p: layer_index(p) for p in adapters[0].modules}
    if any(v is None for v in idx.values()):
        bad = [p for p, v in idx.items() if v is None][:3]
        sys.exit(f"--group-weights: modul tanpa nomor lapisan ('.layers.<i>.'): {bad}")
    L = max(idx.values()) + 1
    out = {}
    for p in adapters[0].modules:
        w = gw[group_of(idx[p], L, G)]
        A = np.concatenate([a.modules[p]["A"] for a in adapters], axis=0)
        B = np.concatenate([wi * a.scale * a.modules[p]["B"] for a, wi in zip(adapters, w)], axis=1)
        out[p] = {"A": A, "B": B}
    return out, sum(a.r for a in adapters)


def merge_naive_ab(adapters, weights):
    r0, s0 = adapters[0].r, adapters[0].scale
    if any(a.r != r0 or abs(a.scale - s0) > 1e-9 for a in adapters):
        sys.exit("naive_ab membutuhkan peringkat/scaling yang sama pada semua adapter.")
    out = {}
    for p in adapters[0].modules:
        A = sum(w * a.modules[p]["A"] for a, w in zip(adapters, weights))
        B = sum(w * a.scale * a.modules[p]["B"] for a, w in zip(adapters, weights))
        out[p] = {"A": A, "B": B}
    return out, r0


def compress(A, B, rank):
    """Aproksimasi peringkat-`rank` terbaik dari B @ A lewat QR + SVD matriks kecil."""
    R = A.shape[0]
    if R <= rank:
        return A, B
    Qb, Rb = np.linalg.qr(B)                 # B: (out, R)  -> Qb (out,R), Rb (R,R)
    Qa, Ra = np.linalg.qr(A.T)               # A.T: (in, R) -> Qa (in,R),  Ra (R,R)
    U, S, Vt = np.linalg.svd(Rb @ Ra.T)      # Delta W = Qb (Rb Ra^T) Qa^T
    sq = np.sqrt(S[:rank])
    B_new = Qb @ (U[:, :rank] * sq)
    A_new = (sq[:, None] * Vt[:rank]) @ Qa.T
    return A_new, B_new


def randomized_svd(M, rank, oversample=10, n_iter=2, seed=0):
    rng = np.random.default_rng(seed)
    k = min(rank + oversample, min(M.shape))
    Y = M @ rng.standard_normal((M.shape[1], k)).astype(np.float32)
    for _ in range(n_iter):
        Y, _ = np.linalg.qr(Y)
        Y = M @ (M.T @ Y)
    Q, _ = np.linalg.qr(Y)
    U_b, S, Vt = np.linalg.svd(Q.T @ M, full_matrices=False)
    return (Q @ U_b)[:, :rank], S[:rank], Vt[:rank]


def ties_dense(deltas, density=0.2, lam=1.0):
    """TIES pada daftar Delta W padat (tiap sumber sudah dikali scaling)."""
    trimmed = []
    for d in deltas:
        k = max(1, int(density * d.size))
        thr = np.partition(np.abs(d).ravel(), d.size - k)[d.size - k]
        trimmed.append(np.where(np.abs(d) >= thr, d, 0.0))
    T = np.stack(trimmed)                                 # (S, out, in)
    sign = np.sign(T.sum(axis=0))                         # tanda terpilih (jumlah magnitudo bertanda)
    agree = (np.sign(T) == sign[None]) & (T != 0)
    cnt = agree.sum(axis=0).clip(min=1)
    return lam * (T * agree).sum(axis=0) / cnt


def merge_ties(adapters, rank, density, lam):
    out = {}
    for p in adapters[0].modules:
        D = ties_dense([a.dense(p) for a in adapters], density, lam)
        U, S, Vt = randomized_svd(D, rank)
        sq = np.sqrt(S)
        out[p] = {"B": U * sq, "A": sq[:, None] * Vt}
    return out, rank


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", required=True, help="folder adapter sumber")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="bobot per adapter (dinormalkan ke jumlah 1)")
    ap.add_argument("--group-weights", default=None, help="JSON {\"groups\": [[w_1..w_S], ...]} bobot per kelompok lapisan (hanya method weighted)")
    ap.add_argument("--method", choices=["weighted", "naive_ab", "ties"], default="weighted")
    ap.add_argument("--compress-rank", type=int, default=0, help="kompres hasil ke peringkat ini (0 = tidak)")
    ap.add_argument("--ties-density", type=float, default=0.2)
    ap.add_argument("--ties-lambda", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    adapters = [Adapter(p) for p in args.adapters]
    keys = [set(a.modules) for a in adapters]
    if any(k != keys[0] for k in keys):
        sys.exit("Himpunan modul LoRA tidak sama antar adapter (model/target_modules berbeda?).")
    bases = {a.cfg.get("base_model_name_or_path") for a in adapters}
    if len(bases) > 1:
        sys.exit(f"Model dasar berbeda antar adapter: {bases}")

    group_w = None
    if args.group_weights:
        if args.method != "weighted" or args.weights is not None:
            sys.exit("--group-weights hanya untuk --method weighted dan tidak boleh bersama --weights.")
        group_w = np.array(json.loads(Path(args.group_weights).read_text(encoding="utf-8"))["groups"], dtype=np.float64)
        if group_w.ndim != 2 or group_w.shape[1] != len(adapters):
            sys.exit(f"--group-weights harus berbentuk (G, {len(adapters)}); dapat {group_w.shape}.")
        if (group_w < 0).any() or (group_w.sum(axis=1) <= 0).any():
            sys.exit("Bobot per kelompok harus non-negatif dengan jumlah > 0.")
    w = np.ones(len(adapters)) if args.weights is None else np.array(args.weights, dtype=np.float64)
    if len(w) != len(adapters):
        sys.exit("Jumlah --weights harus sama dengan jumlah --adapters.")
    if (w < 0).any() or w.sum() <= 0:
        sys.exit("Bobot harus non-negatif dengan jumlah > 0.")
    w = w / w.sum()

    if group_w is not None:
        modules, R = merge_concat_grouped(adapters, group_w)
    elif args.method == "weighted":
        modules, R = merge_concat(adapters, w)
    elif args.method == "naive_ab":
        modules, R = merge_naive_ab(adapters, w)
    else:
        modules, R = merge_ties(adapters, args.compress_rank or adapters[0].r, args.ties_density, args.ties_lambda)

    if args.compress_rank and args.method != "ties" and R > args.compress_rank:
        for p, m in modules.items():
            m["A"], m["B"] = compress(m["A"], m["B"], args.compress_rank)
        R = args.compress_rank

    meta = {"method": args.method, "sources": args.adapters, "weights": w.tolist(), "group_weights": None if group_w is None else (group_w / group_w.sum(axis=1, keepdims=True)).tolist(), "rank_out": int(R),
            "compress_rank": args.compress_rank, "ties_density": args.ties_density, "ties_lambda": args.ties_lambda,
            "n_modules": len(modules)}
    save_adapter(modules, adapters[0].cfg, args.out, R, meta)
    print(f"[OK] {args.method} | {len(adapters)} adapter | bobot {np.round(w, 3).tolist()} | peringkat {R} -> {args.out}")


if __name__ == "__main__":
    main()

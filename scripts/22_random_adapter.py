"""
FASE 5-J: Kontrol "adapter acak" (uji hipotesis regularisasi, lih. Fekete dkk., ACL 2025 short).
Membuat N adapter LoRA ACAK (A, B ~ Gaussian dengan simpangan baku per modul = SD adapter terlatih pada template),
menggabungkannya seragam secara eksak (penyambungan), dan opsional mengompres ke peringkat tertentu.
Jika warm-start dari adapter acak sama baiknya dengan warm-start dari adapter bahasa lain, maka keuntungan
"transfer" hanyalah efek regularisasi/inisialisasi, bukan transfer linguistik.

Pemakaian:
  python scripts/22_random_adapter.py --template outputs/adapters/<adapter_javanese> --n 4 --seed 42 --out outputs/merged/qwen2.5-1.5b_random4_s42
  python scripts/22_random_adapter.py --template ... --n 4 --seed 42 --compress-rank 16 --out outputs/merged/qwen2.5-1.5b_warmrand_c16
"""
import argparse
import importlib
import sys
from types import SimpleNamespace

import numpy as np

from lora_io import Adapter, save_adapter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
M14 = importlib.import_module("14_merge_adapters")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compress-rank", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tpl = Adapter(args.template)
    rng = np.random.default_rng(args.seed)
    fake = []
    for _ in range(args.n):
        mods = {}
        for p, m in tpl.modules.items():
            sa, sb = float(m["A"].std()), float(m["B"].std())
            mods[p] = {"A": rng.normal(0, sa, m["A"].shape).astype(np.float32),
                       "B": rng.normal(0, sb, m["B"].shape).astype(np.float32)}
        fake.append(SimpleNamespace(modules=mods, scale=tpl.scale, r=tpl.r))
    w = np.ones(args.n) / args.n
    modules, R = M14.merge_concat(fake, w)
    if args.compress_rank and R > args.compress_rank:
        for p, m in modules.items():
            m["A"], m["B"] = M14.compress(m["A"], m["B"], args.compress_rank)
        R = args.compress_rank
    save_adapter(modules, tpl.cfg, args.out, R, {"method": "random", "n": args.n, "seed": args.seed,
                                                 "compress_rank": args.compress_rank, "template": args.template})
    print(f"[OK] {args.n} adapter acak digabung seragam | peringkat {R} -> {args.out}")


if __name__ == "__main__":
    main()

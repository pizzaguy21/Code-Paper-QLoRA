"""
Unduh NusaX-MT (IndoNLP/nusax, datasets/mt) -> data/raw/nusax_mt/{train,valid,test}.csv
Pemakaian:  python scripts/01b_download_nusax.py
            python scripts/01b_download_nusax.py --local FOLDER_BERISI_CSV
Memeriksa: ukuran split 500/100/400 dan kolom english + 11 bahasa daerah.
"""
import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/mt/"
OUT = Path("data/raw/nusax_mt")
EXPECT = {"train": 500, "valid": 100, "test": 400}
NEED = ["english", "javanese", "sundanese", "balinese", "minangkabau", "banjarese", "indonesian",
        "acehnese", "madurese", "buginese", "ngaju", "toba_batak"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for s in EXPECT:
        dst = OUT / f"{s}.csv"
        if a.local:
            shutil.copyfile(Path(a.local) / f"{s}.csv", dst)
        else:
            urllib.request.urlretrieve(BASE + f"{s}.csv", dst)
        df = pd.read_csv(dst, dtype=str, keep_default_na=False)
        miss = [c for c in NEED if c not in df.columns]
        ok = len(df) == EXPECT[s] and not miss
        print(f"[{'OK' if ok else '!!'}] {s}: {len(df)} baris (harus {EXPECT[s]}); kolom hilang: {miss}")
        if not ok:
            print("Kolom ada:", list(df.columns))
            sys.exit(1)
    print(f"Selesai -> {OUT}")


if __name__ == "__main__":
    main()

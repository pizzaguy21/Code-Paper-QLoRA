"""
FASE 5-A: Bangun dataset instruksi JSONL untuk SEMUA bahasa daerah dari NusaX-MT (X -> Inggris).

NusaX-MT adalah MULTI-PARALEL: baris ke-i di train/valid/test berisi kalimat yang sama dalam 12 bahasa.
Konsekuensinya (penting untuk desain eksperimen):
  * id contoh identik antar bahasa -> subset few-shot (k=50/100/250) berisi kalimat yang SAMA untuk semua bahasa;
  * kemiripan antar bahasa bisa diukur pada kalimat berpasangan (lihat 15_similarity.py).

Masukan : data/raw/nusax_mt/{train,valid,test}.csv     (hasil 01b_download_nusax.py)
Keluaran: data/ml/<bahasa>_<split>.jsonl  (id, lang, instruction, input, output)   + data/ml/meta.json

Pemakaian:
  python scripts/12_build_multilang_data.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

from common_ml import LANG_NAMES, ML_DIR, RAW_DIR, SPLIT_FILES, clean, instruction

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def read_csv(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"Gagal membaca {path}: {last}")


def main():
    ML_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"source": "IndoNLP/nusax datasets/mt", "splits": {}, "languages": sorted(LANG_NAMES)}
    for split, fname in SPLIT_FILES.items():
        p = RAW_DIR / fname
        if not p.exists():
            sys.exit(f"{p} tidak ada. Jalankan scripts/01b_download_nusax.py dulu (atau salin CSV NusaX-MT ke sana).")
        df = read_csv(p)
        need = ["english"] + list(LANG_NAMES)
        miss = [c for c in need if c not in df.columns]
        if miss:
            sys.exit(f"Kolom tidak ditemukan di {fname}: {miss}\nKolom ada: {list(df.columns)}")
        meta["splits"][split] = len(df)
        for lang in LANG_NAMES:
            out = ML_DIR / f"{lang}_{split}.jsonl"
            n_bad = 0
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                for i, row in df.iterrows():
                    src, tgt = clean(row[lang]), clean(row["english"])
                    if not src or not tgt:
                        n_bad += 1
                    rec = {"id": f"{split}-{i}", "lang": lang, "instruction": instruction(lang),
                           "input": src, "output": tgt}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n_bad:
                print(f"PERINGATAN: {lang}/{split}: {n_bad} baris kosong (tetap ditulis agar id sejajar).")
        print(f"[OK] {split}: {len(df)} baris x {len(LANG_NAMES)} bahasa")
    (ML_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Selesai -> {ML_DIR}/<bahasa>_<split>.jsonl")


if __name__ == "__main__":
    main()

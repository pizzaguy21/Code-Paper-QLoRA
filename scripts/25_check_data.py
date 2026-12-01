"""
Pemeriksaan data protokol saling-lepas (dijalankan otomatis oleh 24_run_spac_plan.py sebelum 'run').
Memastikan, untuk setiap bahasa utama: train[0:250] (pool first), train[250:500] (pool second), validation, dan test
tidak memiliki kalimat Inggris (referensi) maupun kalimat sumber yang sama, dan ukuran split sesuai (500/100/400).
Pemakaian: python scripts/25_check_data.py
"""
import re
import sys

from common_ml import MAIN_LANGS, load_jsonl, split_path


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def check(verbose=True):
    problems = []
    for lang in MAIN_LANGS:
        try:
            tr, va, te = (load_jsonl(split_path(lang, s)) for s in ("train", "validation", "test"))
        except FileNotFoundError as e:
            return [f"data tidak ada ({e.filename}); jalankan scripts/12_build_multilang_data.py dulu"]
        if (len(tr), len(va), len(te)) != (500, 100, 400):
            problems.append(f"{lang}: ukuran split {(len(tr), len(va), len(te))} != (500, 100, 400)")
        pools = {"first": tr[:250], "second": tr[250:], "validation": va, "test": te}
        for side, key in (("en", "output"), ("src", "input")):
            sets = {n: {norm(r[key]) for r in rows} for n, rows in pools.items()}
            names = list(sets)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    ov = len(sets[names[i]] & sets[names[j]])
                    if ov:
                        problems.append(f"{lang}: {ov} kalimat ({side}) sama antara {names[i]} dan {names[j]}")
        if verbose:
            print(f"[OK] {lang}: 250/250/100/400 saling-lepas" if not problems else f"[!] {lang}: lihat masalah")
    return problems


if __name__ == "__main__":
    p = check()
    if p:
        print("\nMASALAH:\n  " + "\n  ".join(p))
        sys.exit(1)
    print("Semua pool saling-lepas.")

"""
Fungsi bersama untuk eksperimen multi-bahasa (SimMerge). Taruh di folder scripts/ bersama skrip 12-19.
Prompt HARUS identik di training dan evaluasi -> didefinisikan di satu tempat.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

ML_DIR = Path("data/ml")
RAW_DIR = Path("data/raw/nusax_mt")          # hasil 01b_download_nusax.py (train/valid/test.csv)

# nama kolom NusaX-MT -> nama bahasa untuk prompt
LANG_NAMES = {
    "javanese": "Javanese", "sundanese": "Sundanese", "balinese": "Balinese",
    "minangkabau": "Minangkabau", "banjarese": "Banjarese", "indonesian": "Indonesian",
    "acehnese": "Acehnese", "madurese": "Madurese", "buginese": "Buginese",
    "ngaju": "Ngaju", "toba_batak": "Toba Batak",
}
# 5 bahasa target utama (semuanya didukung NLLB-200, jadi ada baseline MT khusus)
MAIN_LANGS = ["javanese", "sundanese", "balinese", "minangkabau", "banjarese"]
# bahasa yang hanya jadi SUMBER transfer (bukan target)
EXTRA_SOURCE = ["indonesian"]
# kode FLORES-200 untuk baseline NLLB
NLLB_CODES = {"javanese": "jav_Latn", "sundanese": "sun_Latn", "balinese": "ban_Latn",
              "minangkabau": "min_Latn", "banjarese": "bjn_Latn", "indonesian": "ind_Latn"}

SPLIT_FILES = {"train": "train.csv", "validation": "valid.csv", "test": "test.csv"}


def instruction(lang: str) -> str:
    return f"Translate the following {LANG_NAMES[lang]} text into English."


def user_message(instr: str, text: str) -> str:
    return f"{instr}\n\n{text}"


def to_prompt_completion(ex: dict) -> dict:
    """Format 'conversational prompt-completion' TRL: loss hanya pada completion."""
    return {
        "prompt": [{"role": "user", "content": user_message(ex["instruction"], ex["input"])}],
        "completion": [{"role": "assistant", "content": ex["output"]}],
    }


def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s))
    return re.sub(r"\s+", " ", s).strip()


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_path(lang: str, split: str) -> Path:
    return ML_DIR / f"{lang}_{split}.jsonl"


def select_train(rows, n, seed):
    """Urutan acak tetap (berdasarkan INDEKS, jadi identik untuk semua bahasa karena NusaX multi-paralel);
    subset kecil selalu bagian dari subset besar (bersarang)."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    if n is not None:
        order = order[:n]
    return [rows[i] for i in order]


def short_model(name: str) -> str:
    return name.split("/")[-1].lower().replace("-instruct", "")


def adapter_name(model: str, lang: str, k, init: str, seed: int, r: int = 16, pool: str = "all") -> str:
    """Konvensi nama adapter yang dipakai skrip 13 dan orkestrator 18."""
    suffix = "" if pool == "all" else f"_pool{pool}"
    return f"{short_model(model)}_{lang}_k{k}_{init}_r{r}_s{seed}{suffix}"


def apply_pool(rows, pool: str):
    """pool 'first' = 250 kalimat train pertama, 'second' = 250 terakhir (kontrol: kalimat sumber & target saling lepas)."""
    if pool == "first":
        return rows[:250]
    if pool == "second":
        return rows[250:]
    return rows

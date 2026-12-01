"""
FASE 5-E: Menghasilkan terjemahan X->Inggris untuk SATU bahasa daerah (model dasar 4-bit, opsional + adapter).
Turunan 04_generate.py (decoding greedy deterministik, prompt identik dengan training).

Pemakaian:
  python scripts/16_generate_ml.py --lang javanese --limit 16                       # tes cepat
  python scripts/16_generate_ml.py --lang javanese                                  # zero-shot model dasar
  python scripts/16_generate_ml.py --lang sundanese --adapter outputs/adapters/<run> --tag jav2sun_transfer
  python scripts/16_generate_ml.py --lang javanese --split validation --adapter outputs/merged/jv_uniform --tag jv_uniform
Keluaran: outputs/ml_predictions/<tag>__<lang>_<split>.jsonl dan .meta.json   (proses MELANJUTKAN bila terputus)
"""
import argparse
import json
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from common_ml import LANG_NAMES, load_jsonl, short_model, split_path, user_message

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PRED_DIR = Path("outputs/ml_predictions")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--lang", required=True, choices=sorted(LANG_NAMES))
    ap.add_argument("--adapter", default=None, help="folder adapter LoRA; model dasar diambil dari adapter_config.json")
    ap.add_argument("--split", default="test", choices=["test", "validation", "train"])
    ap.add_argument("--quant", default="4bit", choices=["4bit", "fp16"])
    ap.add_argument("--shots", type=int, default=0, help="jumlah contoh few-shot dari train (0 = zero-shot)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="hanya N kalimat pertama (hasil digabung saat dijalankan penuh)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


# ----------------------------------------------------------------------------- bagian tanpa torch
def pick_shots(train_rows, k, seed):
    """Contoh few-shot TETAP untuk semua kalimat uji; hindari yang terlalu pendek/panjang."""
    if k <= 0:
        return []
    pool = [r for r in train_rows if 8 <= len(r["input"].split()) <= 30]
    return random.Random(seed).sample(pool, k)


def build_messages(ex, shots):
    msgs = []
    for s in shots:
        msgs.append({"role": "user", "content": user_message(s["instruction"], s["input"])})
        msgs.append({"role": "assistant", "content": s["output"]})
    msgs.append({"role": "user", "content": user_message(ex["instruction"], ex["input"])})
    return msgs


_QUOTES = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]


def clean_output(text: str) -> str:
    """Hanya merapikan FORMAT. Kalimat sumber satu baris, jadi terjemahan yang benar juga satu baris."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    while len(lines) > 1 and re.search(r"translat", lines[0], re.I) and lines[0].endswith(":"):
        lines.pop(0)                                   # "Here is the translation:"
    t = lines[0] if lines else ""
    t = re.sub(r"^(?:english\s+)?translation\s*:\s*", "", t, flags=re.I)
    for a, b in _QUOTES:
        if len(t) >= 2 and t[0] == a and t[-1] == b:
            t = t[1:-1].strip()
            break
    return t


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        done.add(json.loads(line)["id"])
                    except Exception:  # noqa: BLE001
                        pass
    return done


def run_generation(items, gen_fn, out_path: Path, batch_size: int, meta_fields: dict):
    """items: list of dict(id, src, ref, prompt). gen_fn(list[str]) -> list[(text, n_new, hit_max)].
    Menulis tiap batch segera ke JSONL -> aman jika terputus; id yang sudah ada dilewati."""
    done = load_done(out_path)
    todo = [it for it in items if it["id"] not in done]
    print(f"Total {len(items)} | sudah selesai {len(items) - len(todo)} | akan diproses {len(todo)}")
    todo.sort(key=lambda it: len(it["prompt"]), reverse=True)   # batch terpanjang dulu: OOM ketahuan di awal
    t0 = time.time()
    n_done = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        results = gen_fn([b["prompt"] for b in batch])
        with open(out_path, "a", encoding="utf-8", newline="\n") as f:
            for b, (text, n_new, hit_max) in zip(batch, results):
                rec = {"id": b["id"], "src": b["src"], "ref": b["ref"],
                       "hyp_raw": text, "hyp": clean_output(text),
                       "n_new_tokens": n_new, "hit_max": hit_max, **meta_fields}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        n_done += len(batch)
        el = time.time() - t0
        print(f"  {n_done}/{len(todo)} | {el:.0f}s | sisa ±{el / n_done * (len(todo) - n_done) / 60:.1f} menit")
    return n_done


# ----------------------------------------------------------------------------- utama
def main():
    args = parse_args()
    data_path = split_path(args.lang, args.split)
    if not data_path.exists():
        sys.exit(f"{data_path} tidak ada. Jalankan scripts/12_build_multilang_data.py dulu.")
    rows = load_jsonl(data_path)
    if args.limit:
        rows = rows[:args.limit]
    shots = pick_shots(load_jsonl(split_path(args.lang, "train")), args.shots, args.seed)

    model_name = args.model
    adapter_dir = Path(args.adapter) if args.adapter else None
    if adapter_dir:
        cfg_path = adapter_dir / "adapter_config.json"
        if not cfg_path.exists():
            sys.exit(f"{cfg_path} tidak ada. Pastikan training penuh sudah selesai dan path adapter benar.")
        base = json.loads(cfg_path.read_text(encoding="utf-8")).get("base_model_name_or_path")
        if base:
            model_name = base
    short = short_model(model_name)
    tag = args.tag or (f"{adapter_dir.name}_{args.quant}" if adapter_dir
                       else f"{short}_{args.quant}_{args.shots}shot")
    out_path = PRED_DIR / f"{tag}__{args.lang}_{args.split}.jsonl"
    print(f"Kondisi: {tag} | model dasar: {model_name} | split: {args.split} ({len(rows)} kalimat)")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        sys.exit("CUDA tidak tersedia. Jalankan scripts/00_check_env.py dulu.")
    free, total = torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)} | VRAM bebas {free / 1024**3:.2f} / {total / 1024**3:.2f} GB")

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"                       # wajib untuk generasi batch
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kw = dict(device_map={"": 0}, dtype=torch.float16, attn_implementation="sdpa")
    if args.quant == "4bit":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    print(f"VRAM setelah muat: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    gen_cfg = dict(do_sample=False, num_beams=1, repetition_penalty=1.0,
                   temperature=None, top_p=None, top_k=None, max_new_tokens=args.max_new_tokens)
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])

    def gen_once(prompts):
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            out = model.generate(**enc, pad_token_id=tok.pad_token_id, **gen_cfg)
        new = out[:, enc["input_ids"].shape[1]:].cpu()
        texts = tok.batch_decode(new, skip_special_tokens=True)
        res = []
        for row, text in zip(new.tolist(), texts):
            hit_eos = any(t in eos_ids for t in row)
            n_new = next((j for j, t in enumerate(row) if t in eos_ids), len(row))
            res.append((text.strip(), n_new, not hit_eos))
        return res

    def gen_safe(prompts):
        try:
            return gen_once(prompts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(prompts) == 1:
                raise
            mid = len(prompts) // 2
            print(f"  OOM pada batch {len(prompts)}; dibelah menjadi {mid} + {len(prompts) - mid}")
            return gen_safe(prompts[:mid]) + gen_safe(prompts[mid:])

    items = []
    for r in rows:
        prompt = tok.apply_chat_template(build_messages(r, shots), tokenize=False, add_generation_prompt=True)
        items.append({"id": r["id"], "src": r["input"], "ref": r["output"], "prompt": prompt})

    meta_fields = {"condition": tag, "lang": args.lang}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    run_generation(items, gen_safe, out_path, args.batch_size, meta_fields)
    elapsed = time.time() - t0

    # ----- ringkasan dari SEMUA baris di file (termasuk hasil run sebelumnya) -----
    recs = [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r["id"] in {it["id"] for it in items}]
    n_changed = sum(1 for r in recs if r["hyp"] != r["hyp_raw"].strip())
    n_empty = sum(1 for r in recs if not r["hyp"])
    n_max = sum(1 for r in recs if r["hit_max"])
    avg_new = sum(r["n_new_tokens"] for r in recs) / max(len(recs), 1)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\n== Ringkasan {tag} ==")
    print(f"  hipotesis: {len(recs)}/{len(items)} | rata-rata token baru {avg_new:.1f} | "
          f"kosong {n_empty} | mencapai batas panjang {n_max} | diubah pembersihan format {n_changed}")
    print(f"  puncak VRAM {peak:.2f} GB | waktu run ini {elapsed / 60:.1f} menit")
    for r in recs[:3]:
        print(f"\n  SRC: {r['src'][:110]}\n  REF: {r['ref'][:110]}\n  HYP: {r['hyp'][:110]}")

    meta = {
        "tag": tag, "lang": args.lang, "split": args.split, "model": model_name,
        "adapter": str(adapter_dir) if adapter_dir else None, "quant": args.quant,
        "shots": [s["id"] for s in shots], "gen_config": gen_cfg,
        "prompt_template": "instruction + '\\n\\n' + input, chat template Qwen (system default)",
        "n": len(recs), "n_empty": n_empty, "n_hit_max": n_max, "n_cleaned_changed": n_changed,
        "peak_vram_gb": round(peak, 2), "created_utc": datetime.now(timezone.utc).isoformat(),
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)},
    }
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""
FASE 5-G: Baseline MT khusus (NLLB-200) zero-shot X->Inggris, format keluaran sama dengan 16_generate_ml.py.

Pemakaian:
  python scripts/19_nllb_baseline.py --lang javanese --limit 16
  python scripts/19_nllb_baseline.py --lang javanese --model facebook/nllb-200-distilled-600M --tag nllb600m_zs
Keluaran: outputs/ml_predictions/<tag>__<lang>_<split>.jsonl (+ .meta.json) -- proses MELANJUTKAN bila terputus.
Catatan: decoding greedy (num_beams=1) agar sebanding dengan LLM; tambahkan --beams 4 untuk skor terbaik NLLB.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from common_ml import NLLB_CODES, load_jsonl, split_path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PRED_DIR = Path("outputs/ml_predictions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=sorted(NLLB_CODES))
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--tag", default="nllb600m_zs")
    ap.add_argument("--split", default="test", choices=["test", "validation", "train"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    rows = load_jsonl(split_path(args.lang, args.split))
    if args.limit:
        rows = rows[:args.limit]
    out_path = PRED_DIR / f"{args.tag}__{args.lang}_{args.split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{args.tag} | {args.lang} | total {len(rows)} | sisa {len(todo)}")

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    if not torch.cuda.is_available():
        sys.exit("CUDA tidak tersedia.")
    tok = AutoTokenizer.from_pretrained(args.model, src_lang=NLLB_CODES[args.lang])
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.float16).to("cuda").eval()
    bos = tok.convert_tokens_to_ids("eng_Latn")
    todo.sort(key=lambda r: len(r["input"]), reverse=True)
    t0 = time.time()
    for i in range(0, len(todo), args.batch_size):
        b = todo[i:i + args.batch_size]
        enc = tok([r["input"] for r in b], return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=args.beams, do_sample=False,
                                 max_new_tokens=args.max_new_tokens)
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        with open(out_path, "a", encoding="utf-8", newline="\n") as f:
            for r, t in zip(b, texts):
                f.write(json.dumps({"id": r["id"], "src": r["input"], "ref": r["output"], "hyp_raw": t,
                                    "hyp": t.strip(), "n_new_tokens": None, "hit_max": False,
                                    "condition": args.tag, "lang": args.lang}, ensure_ascii=False) + "\n")
        print(f"  {min(i + args.batch_size, len(todo))}/{len(todo)} | {time.time() - t0:.0f}s")
    meta = {"tag": args.tag, "lang": args.lang, "split": args.split, "model": args.model, "beams": args.beams,
            "created_utc": datetime.now(timezone.utc).isoformat(), "torch": torch.__version__}
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

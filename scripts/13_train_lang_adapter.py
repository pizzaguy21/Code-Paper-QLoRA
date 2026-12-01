"""
FASE 5-D: Fine-tuning QLoRA (NF4 4-bit) X->Inggris untuk SATU bahasa daerah (GPU 6 GB, RTX 2060, fp16).
Turunan langsung dari 03_train_qlora.py (konfigurasi sama); tambahan: --lang, --init-adapter (warm-start).

Pemakaian (PowerShell, venv aktif, dari akar proyek):
  python scripts/13_train_lang_adapter.py --lang javanese --smoke                 # tes 3 langkah
  python scripts/13_train_lang_adapter.py --lang javanese --train-size 500        # adapter dingin (cold-start)
  python scripts/13_train_lang_adapter.py --lang sundanese --train-size 100 --init-adapter outputs/merged/sun_warm --init-tag simmerge
Keluaran: outputs/adapters/<model>_<lang>_k<k>_<init>_r<r>_s<seed>/ (adapter + train_summary.json)
"""
import argparse
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from common_ml import (LANG_NAMES, adapter_name, apply_pool, load_jsonl, select_train, split_path,
                       to_prompt_completion)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ADAPTER_ROOT = Path("outputs/adapters")
LOG_ROOT = Path("outputs/logs")
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--lang", required=True, choices=sorted(LANG_NAMES))
    ap.add_argument("--init-adapter", default=None, help="folder adapter untuk warm-start (hasil 14_merge_adapters.py)")
    ap.add_argument("--pool", default="all", choices=["all", "first", "second"],
                    help="kontrol kalimat-lepas: first=train[0:250], second=train[250:500]")
    ap.add_argument("--init-tag", default="cold", help="label inisialisasi untuk nama run (cold/uniform/simmerge/...)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--train-size", type=int, default=None, help="pakai N contoh train pertama (urutan acak tetap; bersarang)")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None, help="default: 2 x r")
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--optim", default="paged_adamw_8bit",
                    help="jika error di Windows: coba adamw_8bit, lalu adamw_torch")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-file", default=None, help="JSONL latih khusus (menggantikan train bahasa --lang; --pool diabaikan jika 'all')")
    ap.add_argument("--val-file", default=None, help="JSONL validasi khusus (menggantikan validation bahasa --lang)")
    ap.add_argument("--final-epoch", action="store_true",
                    help="simpan adapter EPOCH TERAKHIR (tanpa memilih checkpoint terbaik): dipakai untuk grid epoch yang adil")
    ap.add_argument("--smoke", action="store_true", help="tes cepat 3 langkah (16 contoh train, 8 val)")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def make_sft_config(SFTConfig, cfg, optim):
    """Periksa SEMUA parameter terhadap versi TRL/Transformers yang terpasang sebelum membuat config,
    lalu coba optimizer cadangan jika yang diminta tidak dikenal (dicatat di summary, bukan diam-diam)."""
    import dataclasses

    valid = {f.name for f in dataclasses.fields(SFTConfig)}
    unknown = sorted(k for k in cfg if k not in valid)
    if unknown:
        sys.exit("SFTConfig versi ini tidak mengenal parameter: " + ", ".join(unknown) +
                 "\nKirim daftar ini ke mentor (jangan dihapus manual: bisa mengubah hasil eksperimen).")
    candidates = [optim] + [o for o in ("adamw_8bit", "adamw_torch") if o != optim]
    for i, opt in enumerate(candidates):
        try:
            sft = SFTConfig(**{**cfg, "optim": opt})
            if i > 0:
                print(f"PERINGATAN: optimizer '{optim}' tidak dikenal; memakai '{opt}'. "
                      "Ini akan dicatat di train_summary.json dan harus ditulis di paper.")
            return sft
        except ValueError as e:
            if "optim" in str(e).lower() and i < len(candidates) - 1:
                print(f"Optimizer '{opt}' ditolak ({str(e)[:100]}); coba cadangan berikutnya.")
                continue
            raise


def main():
    args = parse_args()
    k_name = args.train_size if args.train_size is not None else "all"
    init_tag = args.init_tag if args.init_adapter else "cold"
    run_name = args.run_name or adapter_name(args.model, args.lang, k_name, init_tag, args.seed, args.lora_r, args.pool)
    if args.smoke:
        run_name = "smoke_" + run_name
    adapter_dir = ADAPTER_ROOT / run_name
    ckpt_dir = adapter_dir / "checkpoints"
    log_dir = LOG_ROOT / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    # --------- data (tanpa torch dulu: jika file belum ada, gagal cepat) ---------
    tr_path, va_path = split_path(args.lang, "train"), split_path(args.lang, "validation")
    if args.train_file:
        tr_path = Path(args.train_file)
    if args.val_file:
        va_path = Path(args.val_file)
    for p in (tr_path, va_path):
        if not p.exists():
            sys.exit(f"{p} tidak ada. Jalankan scripts/12_build_multilang_data.py dulu.")
    if args.init_adapter and not (Path(args.init_adapter) / "adapter_config.json").exists():
        sys.exit(f"--init-adapter {args.init_adapter}: adapter_config.json tidak ada.")
    train_rows = select_train(apply_pool(load_jsonl(tr_path), args.pool), args.train_size, args.seed)
    val_rows = load_jsonl(va_path)
    if args.smoke:
        train_rows, val_rows = train_rows[:16], val_rows[:8]
    print(f"Run: {run_name} | train {len(train_rows)} | validation {len(val_rows)}")

    # --------- impor berat ---------
    import torch
    import transformers
    import trl
    import peft
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              TrainerCallback, set_seed)
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        sys.exit("CUDA tidak tersedia. Jalankan scripts/00_check_env.py dan perbaiki dulu.")
    set_seed(args.seed)
    free, total = torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)} | VRAM bebas {free / 1024**3:.2f} / {total / 1024**3:.2f} GB")
    if free / 1024**3 < 4.0:
        print("PERINGATAN: VRAM bebas < 4 GB. Tutup Chrome/Discord/aplikasi lain yang memakai GPU "
              "(cek `nvidia-smi`) sebelum melanjutkan.")

    train_ds = Dataset.from_list([to_prompt_completion(r) for r in train_rows])
    val_ds = Dataset.from_list([to_prompt_completion(r) for r in val_rows])

    # --------- tokenizer & model 4-bit ---------
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,     # fp16, BUKAN bf16 (RTX 2060)
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    model.config.torch_dtype = torch.float16
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha or 2 * args.lora_r,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
    )
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)   # warm-start
        print(f"Warm-start dari {args.init_adapter}")
    else:
        model = get_peft_model(model, lora_cfg)
    # GradScaler fp16 mensyaratkan parameter yang dilatih berformat fp32
    for _, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Parameter terlatih: {n_train / 1e6:.1f} M dari {n_all / 1e6:.1f} M ({100 * n_train / n_all:.2f}%)")
    print(f"VRAM setelah muat model: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # --------- konfigurasi training ---------
    cfg = dict(
        output_dir=str(ckpt_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,                        # desimal <1 = rasio dari total langkah (v5: warmup_ratio dihapus)
        weight_decay=0.0,
        max_grad_norm=0.3,
        optim=args.optim,
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
        dataloader_num_workers=0,
    )
    if args.final_epoch:
        cfg.update(save_strategy="no", load_best_model_at_end=False)
        cfg.pop("metric_for_best_model", None), cfg.pop("greater_is_better", None)
    if args.smoke:
        cfg.update(max_steps=3, eval_strategy="no", save_strategy="no",
                   load_best_model_at_end=False, logging_steps=1)
        cfg.pop("metric_for_best_model", None), cfg.pop("greater_is_better", None)
    sft_cfg = make_sft_config(SFTConfig, cfg, args.optim)
    args.optim_used = getattr(sft_cfg.optim, "value", str(sft_cfg.optim))

    t0 = time.time()
    log_file = log_dir / "log.jsonl"

    class LogCallback(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if not logs:
                return
            peak = torch.cuda.max_memory_allocated() / 1024**3
            rec = {"step": state.global_step, "epoch": round(state.epoch or 0, 3), **logs,
                   "peak_vram_gb": round(peak, 2), "elapsed_s": round(time.time() - t0, 1)}
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            show = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in logs.items()
                    if k in ("loss", "eval_loss", "learning_rate", "grad_norm", "mean_token_accuracy")}
            print(f"[step {state.global_step}/{state.max_steps}] {show} | puncak VRAM {peak:.2f} GB")

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        callbacks=[LogCallback()],
    )

    _n_cast = 0
    for name, p in trainer.model.named_parameters():
        if p.dtype == torch.bfloat16:
            # Parameter yang dilatih (LoRA) harus fp32 untuk GradScaler
            if p.requires_grad:
                p.data = p.data.to(torch.float32)
            else:
                # Parameter beku bisa tetap fp16
                p.data = p.data.to(torch.float16)
            _n_cast += 1

    for name, b in trainer.model.named_buffers():
        if b.dtype == torch.bfloat16:
            b.data = b.data.to(torch.float16)
            _n_cast += 1

    print(f"Cast {_n_cast} tensor dari bf16 (trainable -> fp32, lainnya -> fp16)")

    torch.cuda.reset_peak_memory_stats()
    try:
        result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    except torch.cuda.OutOfMemoryError:
        print("\nOUT OF MEMORY. Coba berurutan: (1) tutup semua aplikasi yang memakai GPU; "
              "(2) --max-length 320; (3) --lora-r 8; (4) --model Qwen/Qwen2.5-0.5B-Instruct.")
        raise
    except Exception as e:  # noqa: BLE001
        if "optim" in str(e).lower() or "paged" in str(e).lower() or "bitsandbytes" in str(e).lower():
            print(f"\nDugaan masalah optimizer ({args.optim}). Coba: --optim adamw_8bit, "
                  "lalu --optim adamw_torch.")
        raise

    eval_metrics = trainer.evaluate()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\nSelesai dalam {(time.time() - t0) / 60:.1f} menit | puncak VRAM {peak:.2f} GB | "
          f"eval_loss {eval_metrics.get('eval_loss')}")

    if args.smoke:
        print("\n[SMOKE OK] 3 langkah training + evaluasi berhasil. Anda siap menjalankan training penuh.")
    else:
        trainer.model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)
        print(f"Adapter disimpan di {adapter_dir}")

    summary = {
        "run_name": run_name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "n_train_examples": len(train_rows), "n_val_examples": len(val_rows),
        "trainable_params": n_train, "total_params": n_all,
        "peak_vram_gb": round(peak, 2),
        "train_runtime_s": round(result.metrics.get("train_runtime", time.time() - t0), 1),
        "train_metrics": result.metrics, "eval_metrics": eval_metrics,
        "log_history": trainer.state.log_history,
        "env": {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "trl": trl.__version__,
                "peft": peft.__version__, "gpu": torch.cuda.get_device_name(0)},
    }
    (adapter_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()

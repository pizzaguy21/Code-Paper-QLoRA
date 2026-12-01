# EXPERIMENTS

## 2026-11-22/23 — Revision plan: cold vs cttu (Qwen/Qwen2.5-1.5B-Instruct, LoRA k64)

Commands (in order, local GPU):
1. `scripts/24_run_spac_plan.py run --stages C --keep-going` — similarity (lexical_chrf, lexical_vocab) -> `outputs/similarity/`
2. `scripts/36_revision_plan.py run --methods cold,cttu --keep-going` — epoch sweep {3,5,10,20,30}, seed 42, 5 languages, scored on validation
3. `scripts/36_revision_plan.py select --methods cold,cttu` -> `outputs/epoch_selection_rev.json`
4. `scripts/36_revision_plan.py run --methods cold,cttu --seeds 42,43,44` — selected epoch, 3 seeds, scored on test
5. `scripts/36_revision_plan.py report --methods cold,cttu --seeds 42,43,44`

Logs: `logs/run_all_20261122.log`, `logs/run_all_20261122_lanjut.log`, `logs/run_all_lanjut2.log` (UTF-16).
The run was stopped twice because system RAM ran low; it was resumed each time (finished jobs are skipped).
Finished 2026-11-23 06:36, all steps exit 0.

### Epoch selection (macro validation chrF++, seed 42)
| method | 3 | 5 | 10 | 20 | 30 | selected |
|---|---|---|---|---|---|---|
| cold | 29.19 | **30.65** | 29.59 | 29.04 | 28.45 | 5 |
| cttu | 31.91 | **33.13** | 31.54 | 30.67 | 30.54 | 5 |

### Test chrF++ (epoch 5, seeds 42/43/44)
| method | s42 | s43 | s44 | mean |
|---|---|---|---|---|
| cold | 29.87 | 29.28 | 29.99 | 29.71 |
| cttu | 31.98 | 31.80 | 32.07 | **31.95** |

Per language (mean ± std over 3 seeds):
| language | cold | cttu | difference |
|---|---|---|---|
| javanese | 28.35 ± 0.42 | 30.99 ± 0.42 | +2.64 |
| sundanese | 28.66 ± 0.43 | 30.85 ± 0.12 | +2.19 |
| balinese | 28.10 ± 0.26 | 30.06 ± 0.29 | +1.96 |
| minangkabau | 32.34 ± 0.39 | 34.69 ± 0.02 | +2.35 |
| banjarese | 31.11 ± 0.51 | 33.15 ± 0.05 | +2.04 |

Note: cttu beats cold by ~+2.2 chrF++ in every language and every seed; the gap is far larger than the seed-to-seed variation.

## 2026-11-23/24 — Revision plan: additional methods (epoch sweep, seed 42, validation)

Commands (run by the user in their own terminal, log `logs/run_more.log`, UTF-16):
1. `scripts/36_revision_plan.py run --methods cttl,cttt,ctts --keep-going` — 2026-11-23 09:02 to 2026-11-24 06:11, exit 0
2. `scripts/36_revision_plan.py run --methods pooled,pooledft,joint --keep-going` — 2026-11-24 06:11 to 21:27, exit 0

No failed jobs. The internet connection dropped at one point (HF Hub retries); the model was loaded from the local cache.
`pooled` (no fine-tuning) and `joint` (fixed 3 epochs) have no epoch grid; the script already produced their seed-42 test predictions.

### Macro validation chrF++ (seed 42)
| method | 3 | 5 | 10 | 20 | 30 | best |
|---|---|---|---|---|---|---|
| cold | 29.19 | 30.65 | 29.59 | 29.04 | 28.45 | 5 |
| cttu | 31.91 | 33.13 | 31.54 | 30.67 | 30.54 | 5 |
| cttl | 31.94 | 32.97 | 31.05 | 30.99 | 30.81 | 5 |
| cttt | 31.93 | **33.28** | 31.48 | 31.16 | 30.99 | 5 |
| ctts | 32.35 | 33.17 | 31.30 | 30.83 | 30.90 | 5 |
| pooledft | 32.80 | 32.95 | 31.38 | 31.41 | 30.43 | 5 |
| pooled | 29.68 (no epochs) | | | | | – |
| joint | 29.14 (fixed 3 epochs) | | | | | – |

Test chrF++ (seed 42): pooled 28.76, joint 29.01.

2026-12-01: `select --methods cold,cttu,cttl,cttt,ctts,pooledft` -> `outputs/epoch_selection_rev.json`; every method selected epoch 5.

## 2026-12-01 — Revision plan: 3-seed test for all fine-tuned methods

Command: `scripts/36_revision_plan.py run --methods cold,cttu,cttt,ctts,pooledft,cttl --seeds 42,43,44 --keep-going`.
Started 09:14 (log `logs/run_test3seed.log`); stopped at 10:14 because RAM ran low, after 7 jobs.
Resumed by the user in their own terminal at 10:25 (log `logs/run_test3seed_lanjut.log`, UTF-16); finished ~19:55.
93 jobs run, none failed. Scoring: `scripts/17_evaluate_ml.py scores` -> `outputs/ml_results.csv` (351 conditions).

### Macro test chrF++ (epoch 5), from `36_revision_plan.py report`
| method | s42 | s43 | s44 | mean ± std (ddof=0) |
|---|---|---|---|---|
| cttt | 32.42 | 32.15 | 32.27 | **32.28 ± 0.11** |
| ctts | 32.21 | 31.95 | 32.16 | 32.11 ± 0.11 |
| cttl | 32.02 | 31.87 | 32.09 | 31.99 ± 0.09 |
| cttu | 31.98 | 31.80 | 32.07 | 31.95 ± 0.11 |
| pooledft | 31.89 | 31.53 | 31.86 | 31.76 ± 0.16 |
| cold | 29.87 | 29.28 | 29.99 | 29.71 ± 0.31 |

Per language (mean over 3 seeds):
| method | jav | sun | bal | min | ban |
|---|---|---|---|---|---|
| cold | 28.35 | 28.66 | 28.10 | 32.34 | 31.11 |
| cttu | 30.99 | 30.85 | 30.06 | 34.69 | 33.15 |
| cttl | 31.08 | 30.83 | 30.18 | 34.65 | 33.24 |
| cttt | 31.14 | 31.03 | 30.70 | 34.99 | 33.53 |
| ctts | 31.11 | 30.78 | 30.44 | 34.62 | 33.59 |
| pooledft | 31.19 | 30.87 | 29.99 | 34.18 | 32.58 |

Note: every transfer method is ~+2.0–2.6 above cold. The differences among transfer methods (31.76–32.28) are small,
0.1–0.5 points, close to the seed-to-seed variation; no significance test has been run yet.

## 2026-12-01 — Check run (not comparable to `rv_*`)

`chk_cold_e5_s42`: `13_train_lang_adapter.py --lang javanese --train-size 64 --seed 42 --lora-r 16 --pool second --epochs 5`
without `--final-epoch`, so the saved adapter is the checkpoint with the lowest eval_loss (2.55), not the epoch-5 adapter
(eval_loss 2.78). Javanese test chrF++ 27.11 (vs `rv_cold_e5_s42` 28.28). Log `logs/chk_cold_javanese.log`.

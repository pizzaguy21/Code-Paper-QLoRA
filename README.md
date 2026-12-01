# Cross-lingual LoRA adapter transfer for Indonesian regional languages → English (QLoRA, NusaX-MT)

Translation from Indonesian regional languages into English with very little target data (64 sentences).
The question: do LoRA adapters trained on other regional languages, merged and then fine-tuned on the 64 target
sentences, beat an adapter trained on the target language from scratch (*cold*)?

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`, QLoRA NF4, LoRA r=16, alpha=32, all linear projections, fp16
- Data: [NusaX-MT](https://github.com/IndoNLP/nusax) — Javanese, Sundanese, Balinese, Minangkabau, Banjarese (→ English)
- Splits: train 500 / validation 100 / test 400 per language. Source adapters use the first 250 training sentences
  (`--pool first`); the 64 target sentences come from the last 250 (`--pool second`), so the two never overlap.
- Metric: chrF++ (sacrebleu `CHRF(word_order=2)`, corpus level)
- GPU used: NVIDIA RTX 2060 6 GB (peak VRAM ~2.7 GB)

## Methods (`scripts/36_revision_plan.py`)
| method | description |
|---|---|
| cold | target adapter trained from scratch on 64 sentences |
| cttu | 4 source adapters merged uniformly → compressed to r16 → fine-tuned on the 64 target sentences |
| cttl | like cttu, with learned merge weights (`23_spac_learn.py`) |
| cttt | TIES merge → r16 → fine-tune |
| ctts | single best source adapter (validation chrF++) → SVD r16 → fine-tune |
| pooled | one adapter trained on the 4 source languages combined (1,000 pairs), no fine-tuning |
| pooledft | pooled → fine-tuned on the 64 target sentences |
| joint | trained from scratch on 1,000 source pairs + 64 target sentences (3 epochs) |

The epoch count is chosen per method from **validation** chrF++ (seed 42, grid {3, 5, 10, 20, 30}). The test set is used
only after the epoch is chosen, with seeds 42, 43 and 44. Every fine-tuned method selected epoch 5.

## Results (test, chrF++ averaged over 5 languages, epoch 5)
| method | seed 42 | seed 43 | seed 44 | mean |
|---|---|---|---|---|
| cttt | 32.42 | 32.15 | 32.27 | **32.28** |
| ctts | 32.21 | 31.95 | 32.16 | 32.11 |
| cttl | 32.02 | 31.87 | 32.09 | 31.99 |
| cttu | 31.98 | 31.80 | 32.07 | 31.95 |
| pooledft | 31.89 | 31.53 | 31.86 | 31.76 |
| cold | 29.87 | 29.28 | 29.99 | 29.71 |
| joint (seed 42) | 29.01 | | | |
| pooled (seed 42) | 28.76 | | | |

Every fine-tuned transfer method beats cold by ~2.0–2.6 chrF++ in every language and seed. The differences among the
transfer methods are small (0.1–0.5) and have not been tested for significance. Per-language results, the validation
grid and run notes are in [`EXPERIMENTS.md`](EXPERIMENTS.md); per-condition scores are in `outputs/ml_results.csv`.

## Repository layout
| path | contents |
|---|---|
| `scripts/` | all scripts (see the table below) |
| `tests/` | GPU-free tests (merge algebra, orchestrator) — `python -m pytest tests` |
| `outputs/ml_predictions/` | per-sentence predictions (`<tag>__<language>_<split>.jsonl`) |
| `outputs/ml_results.csv` | chrF++/chrF/BLEU per condition (output of `17_evaluate_ml.py scores`) |
| `outputs/epoch_selection_rev.json` | selected epoch per method |
| `outputs/similarity/` | lexical similarity between languages |
| `outputs/logs/`, `logs/` | training logs and run logs (some are UTF-16 encoded) |
| `EXPERIMENTS.md` | notes and results for every run |

Not pushed (see `.gitignore`): `data/` (rebuilt by the scripts), `outputs/adapters/` and `outputs/merged/`
(adapter weights, ~25 GB), `outputs/spac/`, `.venv/`.

## Scripts
| script | purpose | GPU |
|---|---|---|
| 01b_download_nusax.py | download NusaX-MT → `data/raw/nusax_mt/` | - |
| 12_build_multilang_data.py | X→English instruction JSONL for all languages → `data/ml/` | - |
| 25_check_data.py | checks that the first/second/validation/test pools are disjoint | - |
| 13_train_lang_adapter.py | train a QLoRA adapter for one language (`--pool first|second|all`, `--init-adapter`, `--final-epoch`) | yes |
| 14_merge_adapters.py | adapter merging (exact concatenation, per-group weights, naive, TIES, rank compression) | - |
| 15_similarity.py | language/adapter similarity (`profile`, `lexical`, `adapter`, `cka`, `weights`) | - / cka yes |
| 16_generate_ml.py | greedy translation of validation/test (`--adapter`, `--shots`) | yes |
| 17_evaluate_ml.py | chrF++/BLEU, tables, paired bootstrap test | - |
| 19_nllb_baseline.py | NLLB-200 zero-shot | yes |
| 22_random_adapter.py | random-adapter control | - |
| 23_spac_learn.py | learn merge weights | yes |
| 24_run_spac_plan.py | orchestrator for the earlier experiment stages (A, A2, B, C, D, H, E, G, N) | calls the others |
| 26_spac_analysis.py | tables and transfer analysis | - |
| 36_revision_plan.py | orchestrator for the main experiment (methods above) | calls the others |
| 18_run_plan.py, 21_analysis.py | earlier plan (optional) | yes |
| common_ml.py, lora_io.py | data utilities and adapter read/write | - |

Both orchestrators keep track of finished jobs, so they can be stopped and restarted safely (finished jobs are skipped,
and generation resumes from the last saved sentence).

## Reproducing
Environment used: Python 3.12, torch 2.14.1+cu126, transformers 5.18.0, peft 0.21.2, trl 1.14.1,
bitsandbytes 0.50.2, accelerate 1.16.0, datasets 5.2.0, sacrebleu 2.6.0, numpy, pandas.

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
# install the packages above (torch built for your CUDA version)

# data
python scripts/01b_download_nusax.py
python scripts/12_build_multilang_data.py
python scripts/25_check_data.py                 # must print "Semua pool saling-lepas" (all pools disjoint)

# source adapters (250 sentences, pool first) and similarity
python scripts/24_run_spac_plan.py run --stages A,C --keep-going

# main experiment
python scripts/36_revision_plan.py run    --methods cold,cttu,cttl,cttt,ctts --keep-going        # epoch grid, validation
python scripts/36_revision_plan.py run    --methods pooled,pooledft,joint --keep-going
python scripts/36_revision_plan.py select --methods cold,cttu,cttl,cttt,ctts,pooledft            # -> epoch_selection_rev.json
python scripts/36_revision_plan.py run    --methods cold,cttu,cttl,cttt,ctts,pooledft --seeds 42,43,44 --keep-going
python scripts/36_revision_plan.py report --methods cold,cttu,cttl,cttt,ctts,pooledft --seeds 42,43,44
python scripts/17_evaluate_ml.py scores
```
On an RTX 2060, one training run (64 sentences × 5 epochs) takes ~10–13 minutes and one generation pass over the
400 test sentences takes ~6–10 minutes; the full sequence above takes several days.

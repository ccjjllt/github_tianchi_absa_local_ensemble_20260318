# Offline Optimization Log (2026-03-16)

## Goal
- Push fold0 offline F1 toward 0.85 for Tianchi comment ABSA.

## Best Reproducible Score So Far
- `F1 = 0.78384` (fold0)
- Setting:
  - model: `outputs/models/macbert_s42_entity` + `outputs/models/macbert_s42_pair`
  - inference: `pair_none_threshold=0.72`, `keep_topk_per_review=5`, opinion dedup on
- This-session recheck (2026-03-16 later runs):
  - single model recheck best: `F1 = 0.78196` (`macbert_s42`, `th=0.72`, `topk=5`)
  - weighted 2-model ensemble best: `F1 = 0.78248` (`macbert_s42 + fold0_prev`, weights `1.0:0.6`, `th=0.74`, `topk=6`)

## Experiments Tried
- Added label-prior reranking:
  - strong prior boosting and threshold tuning
  - result: degraded (best around 0.767 with priors on)
- Added pair auxiliary relation loss + none-class reweight (`macbert_relaux.yaml`):
  - result: degraded (`F1=0.77231`)
- GPLinker path (`scripts/train_gp_cv.py --tune-threshold`):
  - result: best `F1=0.71137`
- Inference max_length sweep (`160/192/224/256/320`) on best MacBERT:
  - result: unchanged (around `0.78196`)
- Expanded threshold/topk sweep:
  - best remains near `0.783~0.784` for current MacBERT checkpoint
- `roberta-wwm-ext-large` attempts:
  - did not finish within 2-hour runtime budget (both regular and 1-epoch fast config)
- New seed retraining on fixed split (`kfold_seed=42`):
  - `configs/macbert_seed2025.yaml`: best around `F1=0.75805`
  - `configs/macbert_seed3407.yaml`: best around `F1=0.76197`
  - both are weaker than existing secondary checkpoint
- 3-model ensemble (`macbert_s42 + fold0_prev + macbert_s3407`):
  - degraded (`best ~0.7767`)
- Ensemble score-rule variants:
  - `score_non_none` thresholding: degraded (`best ~0.7784`)
  - disable opinion dedup: degraded (`best ~0.7779`)

## Code Changes Introduced
- Added optional prior utilities and optional pair-loss knobs:
  - `pair_none_class_weight`
  - `pair_relation_loss_weight`
- Expanded tuning grid in CV script.
- Added configs:
  - `configs/macbert_relaux.yaml`
  - `configs/roberta_large_e1.yaml`
- Updated MacBERT inference defaults to stronger threshold:
  - `configs/macbert.yaml`
  - `configs/macbert_seed2025.yaml`
- Added reusable ensemble evaluation script:
  - `scripts/ensemble_cv.py`
  - supports multi-checkpoint weighted averaging, threshold/topk search, score mode and dedup switches
- Added config:
  - `configs/macbert_seed3407.yaml`

## Cloud Route Prep (AutoDL)
- Upgraded `scripts/ensemble_cv.py`:
  - supports `--mode val|test`
  - in `test` mode can directly produce test-set prediction from saved model ensembles
  - supports fixed `--pair-none-threshold` and `--keep-topk-per-review` overrides
- Fixed submission checker for official multi-row-per-id style:
  - `scripts/check_submission.py` now validates non-decreasing `id` and exact de-duplicated id coverage/order
  - `submissions/submit_ensemble_m2w106_fold0param_20260316.csv` now passes local format check
- Added cloud configs:
  - `configs/roberta_large_cloud_s42.yaml`
  - `configs/roberta_large_cloud_s2025.yaml`
  - `configs/roberta_large_cloud_s3407.yaml`
- Added AutoDL helper scripts:
  - `scripts/run_autodl_roberta_5fold.sh` (train 5-fold + auto rename model dirs)
  - `scripts/run_autodl_ensemble_cv5.sh` (fold-wise ensemble eval with `{fold}` template to avoid leakage)
  - `scripts/run_autodl_ensemble_test.sh` (test inference + submission format check)
- Added runbook:
  - `reports/autodl_high_vram_runbook_20260316.md`

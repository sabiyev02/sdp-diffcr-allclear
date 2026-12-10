# DiffCR + Sentinel-1 SAR on AllClear (SDP cloud removal)

DiffCR ([Zou et al., IEEE TGRS 2024](https://arxiv.org/abs/2308.04417), [official code](https://github.com/XavierJiezou/DiffCR))
adapted to a subset of the [AllClear](https://github.com/Zhou-Hangyu/allclear) dataset, with Sentinel-1 SAR added as an extra condition.

Three models are trained and tested the same way; only `MODE` in the notebook changes:

| MODE | Model |
|---|---|
| `baseline` | DiffCR, optical only (3 cloudy Sentinel-2 dates, RGB) |
| `early` | SAR added to the condition encoder's input through a zero-initialized conv (1,152 new weights) |
| `crossattn` | Separate SAR encoder + channel cross-attention after each encoder TCFBlock (about 6.5 M new weights) |

All three start from the pretrained DiffCR weights and use a 70 / 10 / 20 % split by region (the same samples for every model),
24 epochs, batch 2, learning rate 5e-5 (SAR weights 10x), EMA decay 0.999, and validation after every epoch.
After every epoch the `last_*` and `best_*` (lowest validation MAE) checkpoints are saved, so training can be resumed.

## How to run
1. Upload this folder to Google Drive as `MyDrive/sdp-diffcr-allclear` (or change `PROJECT_SRC` in cell A1).
2. Open `diffcr_sar_experiments.ipynb` in Google Colab with a GPU runtime (T4). Kaggle also works; see cell A1.
3. Every session: run Part A. It copies the project, installs packages, downloads the pretrained DiffCR weights,
   gets the AllClear subset (from `MyDrive/allclear.tar` if it exists, otherwise downloads about 13 GB) and makes the split.
4. Part B: set `MODE`, run B1 and B2. After a disconnect, run Part A again, then B1 and B2: it continues from the last epoch.
   Use `QUICK_TEST = True` once per model to check that everything runs.
5. Part C (after all three are trained): test metrics PSNR, SSIM, MAE, RMSE, SAM and LPIPS, plus a comparison by SAR availability.

## What was added or changed compared with the official code
| File | Change |
|---|---|
| `diffcr_sar_experiments.ipynb` | **New.** Colab/Kaggle notebook for the three experiments (setup, split, training, evaluation). |
| `data/dataset.py` | **New class `AllClearDiffCR`.** 3 cloudy Sentinel-2 dates (RGB = B4, B3, B2) + paired Sentinel-1 (VV, VH, within ±2 days, zeros if missing), scaled to [-1, 1]. |
| `models/ours/nafnet_sar_crossattn.py` | **New.** DiffCR UNet with SAR; `fusion = "early"` or `"crossattn"`. Starts as exactly DiffCR (zero-initialized SAR weights); missing SAR dates are skipped. |
| `models/palette_v2.py` | **New.** Training loop: separate learning rate for SAR weights, validation every epoch, `best`/`last` checkpoints, resume. |
| `evaluate_allclear.py` | **New.** Test metrics on reflectance in [0, 1], including LPIPS, per-sample CSV. |
| `download_allclear_subset.py` | **New.** Downloads a fixed, resumable subset of AllClear (Sentinel-2 + Sentinel-1). |
| `models/network_x0_dpm_solver.py` | Fixed the broken model import, CPU fallback, `steps` argument for sampling (1 = paper setting), noise-level fix for DPM-Solver, only the two models used here. |
| `core/dpm_solver_pytorch.py` | Fixed a shape bug that only allowed batch size 1 at inference. |
| `core/logger.py` | `LogTracker` rewritten without pandas (crashed with pandas >= 3). |

Pretrained weights, data and checkpoints are not in git (see `.gitignore`); the notebook downloads what it needs.

### Earlier pipeline (optical only, kept for reference)
`colab_diffcr_allclear.ipynb`, `config/allclear_finetune.json`, `data/allclear_dataset.py`, `infer.py` and `evaluate.py`
are the first fine-tuning setup. `evaluate.py` computes metrics with AllClear's formulas (cloudy target pixels ignored)
and the least-cloudy and mosaicing baselines.

## Notes for the analysis
- Metrics use R, G, B only, so they are not directly comparable with AllClear's published 13-band numbers. Compare methods with each other.
- The equations of the SAR integration (in the notation of the DiffCR paper) are described in the project documentation.

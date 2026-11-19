# DiffCR on AllClear (SDP cloud removal)

DiffCR ([Zou et al., IEEE TGRS 2024](https://arxiv.org/abs/2308.04417), [official code](https://github.com/XavierJiezou/DiffCR))
adapted to run on a subset of the [AllClear](https://github.com/Zhou-Hangyu/allclear) dataset.

## What was added or changed compared with the official code
| File | Change |
|---|---|
| `data/allclear_dataset.py` | **New.** Loads AllClear samples (3 cloudy Sentinel-2 images + 1 target), keeps R,G,B (bands 4,3,2), scales to [-1, 1], groups channels per date (9 x 256 x 256). |
| `config/allclear_finetune.json` | **New.** Fine-tuning config: starts from the Sen2_MTC_New weights, sigmoid noise schedule, batch 8, EMA decay 0.999, checkpoints every 2 epochs to Google Drive. |
| `infer.py` | **New.** Runs the model and saves predictions as reflectance `.npy` files (the repo's own test mode only saves contrast-stretched PNGs). |
| `evaluate.py` | **New.** MAE, RMSE, PSNR, SAM, SSIM following AllClear's formulas (cloudy target pixels ignored), plus least-cloudy and mosaicing baselines and a picture grid. |
| `models/network_x0_dpm_solver.py` | Fixed a broken import (model file was renamed), CPU fallback, `steps` argument for sampling (1 = paper setting). |
| `core/dpm_solver_pytorch.py` | Fixed a shape bug that only allowed batch size 1 at inference. |
| `core/logger.py` | `LogTracker` rewritten without pandas (crashed with pandas >= 3). |

Pretrained weights are not in git: the Colab notebook downloads them from the official repo.

## Notes for the analysis
- Metrics here use R, G, B only, so they are not directly comparable with AllClear's published 13-band numbers. Compare methods with each other.
- In the official code, training conditions the network on the noise level gamma in (0, 1), while DPM-Solver sampling passes t x 1000. We kept this unchanged so results match the official implementation.

## How to run
Open `colab_diffcr_allclear.ipynb` in Google Colab (GPU runtime) and run the cells in order.

# outer-mamba2

Swin-T-aligned vision backbone replacing shifted-window self-attention with separable 2D outer-product Mamba-2 (SSD) mixers (`dual` for low-res, linear-memory BF16-safe Triton bidirectional EMA scan for high-res up to `1024x1024+`).

![ImageNet-100 Training Summary](assets/summary_in100.png)

## Install

```bash
pip install -e ".[train,dev]"
```

## Quick start

```python
import torch
from outer_mamba2 import SwinOuterMamba2

model = SwinOuterMamba2.from_pretrained("Angshul/outer-mamba2-swin-t-in100").eval()
x = torch.randn(1, 3, 224, 224)
logits = model(x)                       # (1, 100)
feats = model(x, features_only=True)    # 4 multi-scale NCHW maps (strides 4/8/16/32)
```

## ImageNet-100 Results (`clane9/imagenet-100`, 5,000 val images, BF16)

Model: `SwinOuterMamba2` (`29.78M` params, `113.62 MiB` safetensors, `d_state=32`, `3x3` dw-conv, `mlp_ratio=4.0`). Trained for 10 epochs (~5.03 hr train-only on a single NVIDIA L4, `eff_bs=128`, `0` scaler skips):

- **Phase 1 (Ep 1-2, frozen non-mixer Swin-T weights, `10.93M` trainable):** mixer alignment + detached CE probe (`align_lr=2e-3`). Reached `92.64%` Top-1, `99.10%` Top-5, Stage-4 `cos=0.9381`, `KL(1k, T=2.0)=0.077`.
- **Phase 2 (Ep 3-10, all `29.78M` trainable, `DropPath 0.0 -> 0.1` ramp):** `CE(100-cls) + 0.5 * KL(1000-cls, T=2.0) + 1.0 * (1 - cos)` (`ft_lr=5e-4`, `0.2x` on copied backbone). Recovered monotonically from the Ep 3 unfreeze dip (`89.42%`, `cos=0.8465`, `KL=0.190`) to best at **Ep 10**.

| Model / Eval Head | 100-cls / 100-subset Top-1 | Top-5 | CE (`ls=0`) | Stage-4 `cos` vs Swin-T | `KL(1k, T=2.0)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SwinOuterMamba2** (trained 100-cls head, Ep 10) | **93.22%** | **99.16%** | 0.3324 | 0.9063 | 0.1101 |
| **SwinOuterMamba2** + frozen Swin-T 1k head (0-shot) | **93.56%** | **99.24%** | n/a | 0.9063 | 0.1101 |
| **Swin-T** (`timm` untouched 1k head, 0-shot ref) | 92.84% | 99.22% | n/a | 1.0000 | 0.0000 |

> **Important evaluation caveat:** On the full 1,000-class head, raw 1k Top-1 reads `83.56%` (`T5=95.98%`) for `SwinOuterMamba2` vs `77.62%` (`T5=94.10%`) for Swin-T. That `+5.94 pt` jump is **primarily class-prior shift** from training on 100-class data (at least `10.00%` of val images still fell into the other 900 classes vs `15.22%` for Swin-T), *not* evidence of beating Swin-T on ImageNet-1K. Also note Swin-T was evaluated zero-shot from its 1K checkpoint while `SwinOuterMamba2` was fine-tuned on ImageNet-100 train.

## Inference Benchmark (NVIDIA L4, BF16)

| Model | Backend | Batch / Input | Median Latency | Throughput | Peak Allocated VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Swin-T (`timm`) | window attn | `bs=32`, `224x224` | 34.48 ms | 928.0 img/s | 688.4 MiB |
| **SwinOuterMamba2** | `dual` | `bs=32`, `224x224` | 131.27 ms | 243.8 img/s | 4283.0 MiB |
| Swin-T (`timm`) | window attn | `bs=1`, `224x224` | 14.20 ms | 70.4 img/s | 304.0 MiB |
| **SwinOuterMamba2** | `dual` | `bs=1`, `224x224` | 19.31 ms | 51.8 img/s | 473.7 MiB |
| **SwinOuterMamba2** (`features_only`) | `triton` | `bs=1`, `512x512` | 20.60 ms | 48.5 img/s | 537.3 MiB |
| **SwinOuterMamba2** (`features_only`) | `triton` | `bs=1`, `1024x1024` | 92.01 ms | 10.9 img/s | 1266.3 MiB |

- `dual` (`H * W <= 3600`) materialises dense `L x L` decay matrices, which adds latency (`3.81x`) and VRAM (`6.22x`) vs Swin-T at `bs=32, 224x224` (`1.36x` / `1.56x` at `bs=1`).
- `triton` (`H * W > 3600`) scales linearly in memory: going `224x224 -> 512x512` (`5.22x` pixels) adds `+1.29 ms` and `+63.6 MiB`, and `1024x1024` (`features_only`) runs in `1.27 GiB` (vs `24.0 GiB` just for Stage-1's dense `G` matrix in `dual` BF16).

## Parity & Correctness

- `PatchEmbed` & `PatchMerging` vs `timm==1.0.32` Swin-T: `0.00e+00` (`ds_shifted=True`, `92.6%` of backbone copied: `27.50M / 29.70M`).
- FP32 `dual` vs `triton` (`N=32`, fwd/bwd): `3.81e-06` forward diff; `< 1e-4` in `pytest` across `"rc"` and `"cr"` scan orders.
- `export_hf` (`model.safetensors`) vs `ckpt_best.pt`: `0.00e+00` max logit diff.


## Reproducing ImageNet-100 training

```bash
python scripts/train_in100.py --smoke-test
python scripts/train_in100.py --epochs 10 --align-epochs 2
```

## Provenance & Licensing

- **Code:** MIT (`LICENSE`).
- **Transfer initialization:** `timm/swin_tiny_patch4_window7_224.ms_in1k` (MIT upstream license).
- **Dataset (`clane9/imagenet-100`):** 126,689 train / 5,000 val ImageNet subset (100 classes); subject to ImageNet's non-commercial research and educational terms.

## Tests

```bash
pytest -v
```

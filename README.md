# TPQ-DETR: Research Implementation for UAV Detection

English | [简体中文](README_zh-CN.md)

This repository implements **RT-DETRv2-S (ResNet-18) + TBS + WQC + PTC**, the method described in the current manuscript, for single-class UAV detection in RGB images. The implementation has passed module tests, synthetic-data training and evaluation checks, and a mixed-precision backward-pass check with the full model at 640×640 input resolution. **Formal training on DUT Anti-UAV, Anti-UAV300, and Det-Fly has not been completed. This repository provides neither accuracy claims on these datasets nor trained TPQ checkpoints.**

The baseline uses the official **RT-DETRv2-S R18 configuration**. It is not Ultralytics RT-DETR-L, and its training recipe is not that of the original RT-DETR-R18. The upstream implementation comes from the [official RT-DETR repository](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch). The pinned commit and archive checksum are recorded in `UPSTREAM.json`. Official source code and licensing are retained in `upstream/RT-DETR`; the added modules are in `tpq/`.

## 1. Implementation overview

| Component | File | Implementation |
|---|---|---|
| Complete detector | `tpq/model.py` | `TPQDETR`, `TPQDecoder`, `build_model` |
| TBS: target-preserving background suppression | `tpq/tbs.py` | `TargetPreservingSuppression`, `heatmap_loss` |
| WQC: candidate compensation with a fixed query budget | `tpq/wqc.py` | `select_wqc_indices` |
| PTC: pixel-tolerance curriculum | `tpq/ptc.py` | `PixelToleranceCurriculum` |
| PTC matching, MAL, and strict regression | `tpq/criterion.py` | `PTCMatcher`, `TPQCriterion` |
| Data loading and original-image pixel scale | `tpq/data.py` | `CocoUAVDataset` |
| COCO AP and P/R/F₁ | `tpq/evaluation.py` | `evaluate_coco`, `precision_recall_f1` |
| Training, evaluation, and single-image inference | `train.py`, `evaluate.py`, `predict.py` | Command-line entry points |

The backbone produces C₂, C₃, C₄, and C₅. TBS adds a residual only to C₃ before it enters the HybridEncoder. WQC replaces only the selection of encoder candidates for decoder queries, keeping the total query count fixed at K. PTC affects matching and classification-quality supervision during training only; it is not used at inference.

```python
from tpq.config import load_config
from tpq.model import build_model
from tpq.criterion import TPQCriterion

cfg = load_config("configs/full.yml")
model = build_model(cfg["model"]).cuda().train()
criterion = TPQCriterion(**cfg["criterion"]).cuda()

# images: [B,3,H,W], RGB float32 in [0,1]
# targets: follow Section 3; boxes use normalized cxcywh coordinates
outputs = model(images, targets)
losses = criterion(outputs, targets, progress=current_step / total_steps)
loss = sum(losses.values())  # Each returned term already includes its loss weight.
loss.backward()
```

## 2. Environment

The implementation was checked with Python 3.10.0, PyTorch 2.7.0+cu128, torchvision 0.22.0+cu128, NumPy 1.26.4, SciPy 1.13.0, and Pillow 10.4.0. The GPU detected on the development machine was an **RTX 5060 Laptop GPU**. Validation on an RTX 5090 has not been performed.

The development machine has a project `.venv` that reuses PyTorch from an existing Conda environment. The repository does not include `.venv`, datasets, or model weights. **After cloning, create a new environment as described below.**

On a machine with the existing project environment, enter the project directory and run:

```powershell
cd TPQ-DETR
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On a new machine, use Python 3.10 or 3.11 to create an isolated environment and install the PyTorch versions checked for this project:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The version pairing and CUDA 12.8 wheels are documented on the [official PyTorch previous-versions page](https://pytorch.org/get-started/previous-versions/). An NVIDIA driver compatible with the installed CUDA wheels is required. Check `torch.cuda.is_available()` and run a small validation before training. ONNX and TensorRT were not installed for these checks, and deployment with either has not been validated.

In the commands below, `python` refers to the activated project environment. On the development machine, it can also be replaced with `.\.venv\Scripts\python.exe`.

## 3. Dataset preparation

Prepare **single-class COCO detection JSON files** and the corresponding images for each dataset. Raw tracking annotations cannot be used directly as COCO detection annotations. Train and test each dataset separately, or explicitly define a separate cross-dataset generalization experiment. Datasets are not mixed automatically.

Example directory structure:

```text
data/UAV/
  train/images/...
  val/images/...
  test/images/...
  annotations/train.json
  annotations/val.json
  annotations/test.json
```

Each JSON `images` entry contains `id,file_name,width,height`; each `annotations` entry contains `id,image_id,category_id,bbox,area,iscrowd`. The `bbox=[x,y,w,h]` coordinates are in **original-image pixels**. The `categories` array must contain exactly one category, for example `[{"id":1,"name":"uav"}]`. The dataset category ID need not be 1: it is mapped to label 0 for training and mapped back to its original ID for COCO evaluation.

Keep negative frames with no UAV in `images`, without fabricating bounding boxes. `file_name` is relative to the corresponding image directory. Actual image dimensions must match the JSON metadata. The current training data pipeline does not support ignored regions with `iscrowd=1` and raises an explicit error if they are present.

Use the official dataset splits where available, and keep video sequences separate across splits. Do not randomly assign adjacent frames from the same video to training and testing. The code prevents training and validation from using identical resolved image paths, but **cannot automatically detect renamed copies or different frames from the same video**. Sequence-level separation must be checked manually. Select `best.pth` using only the validation set; reserve the test set for final reporting.

The transforms resize the entire image to the configured resolution and apply horizontal flipping and color augmentation during training. There is no cropping, mosaic augmentation, or letterboxing. This makes `scale_xy=(input_W/original_W,input_H/original_H)` an exact mapping from PTC tolerance in original-image pixels to network-input coordinates. Returned `boxes` use transformed, normalized `cxcywh` coordinates. Targets also include `orig_size=(H,W)`, `input_size=(H,W)`, `scale_xy=(Sx,Sy)`, and `image_id`.

Training clips out-of-bounds boxes and removes invalid boxes. COCO evaluation uses the original annotations and raises an error for ground-truth boxes with nonpositive dimensions. Clean malformed annotations before formal experiments so that training and evaluation use consistent target definitions.

Set these four paths in `configs/base.yml` for the dataset being used:

```yaml
data:
  train_images: D:/Datasets/DUT_Anti_UAV/train/images
  train_annotations: D:/Datasets/DUT_Anti_UAV/annotations/train.json
  val_images: D:/Datasets/DUT_Anti_UAV/val/images
  val_annotations: D:/Datasets/DUT_Anti_UAV/annotations/val.json
```

These are path-format examples only; the project does not download the datasets. Relative data paths are resolved from the working directory in which the command is run. Forward slashes are recommended for Windows paths.

## 4. Training and evaluation

Use the same official COCO initialization for the baseline and all ablations. This checkpoint was downloaded and checked on the development machine. A fresh clone does not include it, so download it first. The download URL comes from the official README retained in the repository:

```powershell
python tools/download_pretrained.py
```

This downloads `weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth`. It can also be downloaded manually from the [official model zoo](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch#model-zoo). When loading COCO weights, the 80-class classification heads and denoising class embeddings have incompatible dimensions with this single-class model; the loader explicitly logs that these are skipped and reinitialized. Other backbone, encoder, and decoder weights must match. The added TBS module is initialized close to an identity mapping. The `anchors` and `valid_mask` caches stored in the official checkpoint are rebuilt dynamically here and are not loaded. Both the baseline and the full model successfully loaded 527 weight tensors. See `weights/initialization_check.json` or the bundled copy at `verification/initialization_check.json`. Use `--weights` to initialize a new training run and `--resume` to restore the complete training state.

```powershell
# Original baseline
python train.py --config configs/baseline.yml --device cuda --weights weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output-dir outputs/DUT/baseline_seed0

# Full TPQ-DETR
python train.py --config configs/full.yml --device cuda --weights weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output-dir outputs/DUT/full_seed0

# 960 input configuration; baseline comparisons must use the same input size and training settings
python train.py --config configs/full_960.yml --device cuda --weights weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output-dir outputs/DUT/full960_seed0
```

Omitting `--weights` uses random initialization, which is suitable for pipeline checks. Do not compare such runs directly with models initialized from pretrained weights. The defaults are 640 input resolution, 120 epochs, and batch size 4; the 960 configuration starts with batch size 2. These are **starting settings that require validation**, not an experimentally optimized recipe. Increase the batch size if GPU memory permits, and keep the training protocol identical across models in each comparison.

A formal training run produces `resolved_config.json`, `run_metadata.json`, `metrics.jsonl`, `last.pth`, and `best.pth`, selected by validation AP. Evaluation uses EMA weights by default. Logs record the number of actual optimizer updates and updates skipped by AMP. The initial AMP scale is 1024 to avoid repeated skipped updates from an excessively large default scale during the random-initialization phase. Resuming is supported only at epoch boundaries and requires matching model, loss, data, and training configurations. Bitwise reproducibility on GPUs is not guaranteed.

```powershell
python train.py --config configs/full.yml --resume outputs/DUT/full_seed0/last.pth --output-dir outputs/DUT/full_seed0 --device cuda

# Select the test set explicitly so validation results are not reported as test results
python evaluate.py --config configs/full.yml --weights outputs/DUT/full_seed0/best.pth --images D:/Datasets/DUT_Anti_UAV/test/images --annotations D:/Datasets/DUT_Anti_UAV/annotations/test.json --output-dir outputs/DUT/full_seed0/test --device cuda

python predict.py --config configs/full.yml --weights outputs/DUT/full_seed0/best.pth --image D:/example_uav.jpg --output outputs/example_prediction.json --device cuda
```

`predict.py` writes a JSON file containing `xywh` boxes in original-image pixels and their scores. Inference requires no ground truth and uses no NMS. For an RGB-to-infrared extension that retains the three-channel backbone, grayscale images can be replicated across three channels. Splits and training configurations for actual infrared experiments must be documented separately.

## 5. Ablation configurations

| Configuration | TBS residual | WQC | Classification supervision | PTC |
|---|---|---|---|---|
| `baseline.yml` | — | — | Original VFL | — |
| `tbs.yml` | ✓ | — | VFL | — |
| `wqc.yml` | — | ✓ | VFL | — |
| `ptc.yml` | — | — | MAL | ✓ |
| `tbs_wqc.yml` | ✓ | ✓ | VFL | — |
| `tbs_ptc.yml` | ✓ | — | MAL | ✓ |
| `wqc_ptc.yml` | — | ✓ | MAL | ✓ |
| `full.yml` | ✓ | ✓ | MAL | ✓ |
| `mal_only.yml` | — | — | MAL with strict IoU | — |
| `supervision_only.yml` | Prior heatmap supervision only | — | VFL | — |
| `full_mal_no_ptc.yml` | ✓ | ✓ | MAL with strict IoU | — |
| `ptc_matching_only.yml` | ✓ | ✓ | MAL with strict quality | Tolerant matching only |
| `ptc_quality_only.yml` | ✓ | ✓ | MAL with tolerant quality | Tolerant quality only |

The current manuscript combines PTC with MAL, so comparing `ptc` directly with the original VFL baseline changes the classification loss as well. Include `mal_only` and compare `full` with `full_mal_no_ptc` to separate any gains from MAL and pixel tolerance itself. WQC-only uses the prior prediction head and heatmap supervision without injecting the C₃ residual. `supervision_only` controls for the effect of auxiliary heatmap supervision alone.

## 6. Implementation conventions

**TBS.** `X=P₂(C₂)`, `L=Gaussian₅×₅,σ=1(X)`, and `H=X−L`; `Z=P₃(C₃)` is bilinearly upsampled to the grid of X. The prior head takes `[X,L,|H|,Z]` as input. Modulation is `X̃=X−α(1−M)⊙H+βM⊙H`, with output `C̃₃=C₃+ηU(X̃)`. The coefficients α, β, and η are constrained by `0.5×sigmoid` and initialized to 0.001. Gaussian filtering uses reflection padding. The prior head uses DW 3×3 → PW 1×1 → SiLU → single-channel 1×1; U uses DW 3×3/stride2 → PW 1×1. These are explicit implementation choices for details not fully specified in the manuscript.

**Heatmap.** Targets are sampled at grid-pixel centers using Gaussians centered on ground-truth boxes. Each standard deviation is half the corresponding box width or height on the grid, with a minimum of 1. Multiple targets are combined by taking their maximum. Foreground and background losses are separately normalized by their respective soft-weight sums for each image. Ground truth supervises the prediction head only and is not passed to WQC.

**WQC.** S₀ is the Top-K set of valid candidates. The first K−Kᵣ candidates are retained. Compensation candidates are selected only from the stride-8 level and outside the original S₀. The default prior threshold is 0.5, and the ranking score is `rᵢ=mᵢ(1−pᵢ)`. At most one compensation candidate is taken from each nonoverlapping 2×2 grid block. If fewer than Kᵣ candidates qualify, the remaining slots are filled in the original ranking order, guaranteeing exactly K distinct candidates. Defaults are K=300 and Kᵣ=60. Ties favor the smaller flattened index.

WQC operates on the valid-anchor pool and uses stable sorting. The original upstream query selection does not use exactly the same invalid-candidate filtering or tie-breaking rules. Consequently, the WQC path with Kᵣ=0 is not guaranteed to be bitwise identical to the original selection. The strict original baseline uses `use_wqc=false` and calls the official selection function directly. Output equivalence under identical weights has been tested.

**PTC.** The default tolerance is δ₀=1 **original-image pixel**, converted to input coordinates using each image's actual Sx and Sy. Only the reference ground-truth box used in quality computation is translated; its width and height remain fixed, and `qδ≥q₀` is guaranteed. Translated boxes are not clipped back to image boundaries. The mixing coefficient decays with both target size in the input image and training progress. Defaults are `ρmax=0.5,s₀=16`, with ρ=0 during the final 20% of training. In the 960 configuration, s₀ remains 16 input pixels and is not automatically scaled with resolution.

`q̄=q₀+ρ(qδ−q₀)` is used for positive MAL quality targets and the Hungarian matching reward. The positive target is `stopgrad(q̄^γ)`. Following the manuscript formula, negative examples use a differentiable `p^γ` weight (γ=2); this negative weight is not detached. This convention must remain consistent in the paper and all MAL control experiments. All L1/GIoU regression always uses the original ground truth. The denoising branch retains official VFL supervision and strict regression, without PTC.

**Training recipe.** The trainer is a single-GPU pipeline designed to reproduce tolerance in original-image pixels. It uses AdamW, warmup/cosine scheduling, EMA, and explicitly defined image transforms. The baseline network and original VFL loss come from the official implementation, but this project's augmentations and schedule do not fully reproduce the official COCO training recipe. Retrain the baseline on all three UAV datasets using this pipeline; official COCO AP is not a substitute.

## 7. Metrics and validation scope

Evaluation reports percentage values for AP (IoU 0.50:0.95), AP50, AP75, APs/APm/APl, AR100, P, R, and F1, together with TP/FP/FN counts. For a single class, AP is numerically equal to the metric commonly called mAP. Standard COCO `maxDets=[1,10,100]` is used; size groups absent from the data are reported as `null`. AP inputs are not filtered by the P/R confidence threshold: up to 100 boxes per image are retained by score. Default P/R/F₁ thresholds are confidence=0.25 and IoU=0.5. Across models, use identical thresholds or the same threshold-selection procedure based exclusively on validation data.

Dataset-specific tracking scores, temporal track association, and the official Anti-UAV tracking evaluation protocol are not implemented. This project performs per-frame **object detection**. Complexity comparisons require matching input resolution, counted operators, and model-fusion state. FPS must be measured separately on the same device with the same inference settings; it cannot be inferred from FLOPs.

To count parameters:

```powershell
python tools/model_info.py
```

For the unfused single-class models in this version, the baseline has **20,083,028 parameters (20.083028 M)** and the full method has **20,123,160 parameters (20.123160 M)**, an increase of **40,132**. These totals include 512 denoising-embedding parameters used only during training. PTC itself adds no inference parameters. These counts apply to this repository's configurations; placeholder counts from earlier manuscript drafts or counts from other RT-DETR implementations do not apply.

### Measured computational complexity

```powershell
python tools/profile_complexity.py --sizes 640 960
```

| Model | Params (M) | FLOPs @640×640 (G) | FLOPs @960×960 (G) |
|---|---:|---:|---:|
| RT-DETRv2-S baseline | 20.083028 | 61.1359232 | 134.9912832 |
| Full TPQ-DETR | 20.123160 | 62.6047488 | 138.2961408 |

Counts use one image, FP32, evaluation mode, and no RepVGG reparameterization or Conv/BN fusion, with 1 MAC=2 FLOPs. PyTorch `FlopCounterMode` counts convolutions, linear layers, and attention matrix multiplications, including the functional Gaussian convolution in TBS. It excludes biases, normalization, activations, elementwise operations, interpolation/grid sampling, WQC sorting and indexing, and data movement. These values therefore represent the main floating-point computations within a defined operator scope, rather than every operator instruction or measured inference latency.

Profiling explicitly uses math SDPA to avoid missing CPU fused attention in the current PyTorch counter. The 640 result was independently cross-checked against GPU counting. Per-operator details and records of uncounted operators are in `verification/complexity_report.json`. PTC and the denoising training branch are excluded from these inference FLOPs. Published comparisons should apply the same counting and fusion conventions to every model, rather than directly mixing these values with FLOPs reported for deployed models in other papers.

To repeat the implementation checks:

```powershell
python -m unittest discover -s tests -v
python tools/smoke_train.py --device cuda
python tools/verify_full_model.py --device cuda
```

At delivery, **all 78 tests passed**. Coverage includes TBS gradients and heatmaps; WQC's fixed budget, valid candidates, uniqueness, and CPU/CUDA agreement; PTC geometry and curriculum; equivalence with the original criterion; strict regression; original denoising supervision; empty ground truth; COCO metrics; training/validation path separation; and checkpoint state.

`smoke_train.py` temporarily generates four synthetic images, including a negative frame, verifies two actual optimizer updates, then reloads the checkpoint and evaluates it. This pipeline check intentionally uses the same synthetic data for training and evaluation, so its AP values have **no experimental significance**. Using `--max-steps` explicitly marks a run as a smoke test. Test weights are removed automatically, leaving only small verification reports. `verify_full_model.py` additionally checks an AMP forward pass, loss computation, backward pass, and one parameter update with the full 640-input configuration: hidden dimension 256, 3 decoder layers, 300 queries, and `num_denoising=100`. Reports are stored in `outputs/smoke/`, with bundled copies in `verification/`.

This version has no real-dataset training results or ONNX/TensorRT deployment validation. Novelty and performance advantages over existing methods have not been established. The next experimental steps are to verify COCO conversions and sequence-level splits, train the baseline, full model, and control ablations separately, and report the resulting measurements in the paper.

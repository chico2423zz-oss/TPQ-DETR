# TPQ-DETR：论文方法的可训练实现

[English](README.md) | 简体中文

此工程实现当前稿件中的 **RT-DETRv2-S（ResNet-18）+ TBS + WQC + PTC**，用于 RGB 图像中单类别无人机检测。代码已经完成模块测试、合成数据训练/评估流程检查，以及完整模型 640×640 输入的混合精度反向传播检查。**尚未在 DUT Anti-UAV、Anti-UAV300 或 Det-Fly 上完成正式训练；不包含这些数据集的精度结论或训练好的 TPQ 权重。**

基线名称要写准确：这里使用 RT-DETRv2-S 的官方 R18 配置，不是 Ultralytics 的 RT-DETR-L，也不是原版 RT-DETR-R18 的训练配方。上游实现来自 [官方 RT-DETR 仓库](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch)，固定提交与归档校验值见 `UPSTREAM.json`。`upstream/RT-DETR` 内保留官方源码及许可，新增模块在 `tpq/`。

## 1. 代码与论文的对应关系

| 内容 | 文件 | 实现位置 |
|---|---|---|
| 完整检测器 | `tpq/model.py` | `TPQDETR`，`TPQDecoder`，`build_model` |
| TBS：目标保持的背景抑制 | `tpq/tbs.py` | `TargetPreservingSuppression`、`heatmap_loss` |
| WQC：固定预算候选补偿 | `tpq/wqc.py` | `select_wqc_indices` |
| PTC：像素容差课程 | `tpq/ptc.py` | `PixelToleranceCurriculum` |
| PTC 匹配、MAL 与严格回归 | `tpq/criterion.py` | `PTCMatcher`、`TPQCriterion` |
| 数据、原图像素尺度 | `tpq/data.py` | `CocoUAVDataset` |
| COCO AP、P/R/F₁ | `tpq/evaluation.py` | `evaluate_coco`、`precision_recall_f1` |
| 训练、评估、单图推理 | `train.py`、`evaluate.py`、`predict.py` | 命令行入口 |

主干输出 C₂、C₃、C₄、C₅；TBS 只向送入 HybridEncoder 的 C₃ 增加残差。WQC 只替换编码器候选到解码器查询的选择过程，总查询数保持 K。PTC 只用于训练的匹配和分类质量监督，推理不调用 PTC。

```python
from tpq.config import load_config
from tpq.model import build_model
from tpq.criterion import TPQCriterion

cfg = load_config("configs/full.yml")
model = build_model(cfg["model"]).cuda().train()
criterion = TPQCriterion(**cfg["criterion"]).cuda()

# images: [B,3,H,W], RGB float32 in [0,1]
# targets: 按第3节约定提供，boxes为归一化cxcywh
outputs = model(images, targets)
losses = criterion(outputs, targets, progress=current_step / total_steps)
loss = sum(losses.values())  # 返回的每一项已经乘过权重
loss.backward()
```

## 2. 环境

本机实际验证环境：Python 3.10.0、PyTorch 2.7.0+cu128、torchvision 0.22.0+cu128、NumPy 1.26.4、SciPy 1.13.0、Pillow 10.4.0；本机检测到的 GPU 是 **RTX 5060 Laptop GPU**。这不等同于已经在你计划训练使用的 RTX 5090 上验证。

开发机在此项目的 `.venv` 中准备了验证环境，该环境借用了现有 Conda 环境中的 PyTorch。仓库不包含 `.venv`、数据集或模型权重；**克隆工程后须按下文重新创建环境**。

在已有项目环境的电脑上，可进入工程目录并执行：

```powershell
cd TPQ-DETR
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

新电脑可用 Python 3.10/3.11 创建独立环境，再安装经本工程验证的 PyTorch 组合：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

上述版本与 CUDA 12.8 轮子对应关系见 [PyTorch 官方历史版本安装页](https://pytorch.org/get-started/previous-versions/)。需要 NVIDIA 驱动能够运行所安装的 CUDA 轮子；训练前执行 `torch.cuda.is_available()` 并做一次小规模检查。这里未安装 ONNX/TensorRT，也未声称完成这些部署验证。

以下命令中的 `python` 均指已激活的项目环境；在当前电脑也可统一替换为 `.\.venv\Scripts\python.exe`。

## 3. 准备三个数据集

每个数据集分别准备 **单类别 COCO detection JSON** 和对应图像。原始跟踪标注不能直接当作 COCO 检测标注输入。三个数据集分别训练/测试，或明确另设跨数据集泛化实验；默认不会自动混合数据集。

示例目录约定：

```text
data/UAV/
  train/images/...
  val/images/...
  test/images/...
  annotations/train.json
  annotations/val.json
  annotations/test.json
```

JSON 中 `images` 包含 `id,file_name,width,height`；`annotations` 包含 `id,image_id,category_id,bbox,area,iscrowd`；`bbox=[x,y,w,h]` 使用**原图像素**。`categories` 恰好一个类别，例如 `[{"id":1,"name":"uav"}]`。数据集类别 ID 可以不是 1，训练统一映射为标签 0，COCO 评价再映射回原类别 ID。

无无人机的负帧保留在 `images` 中，不为它伪造边界框。`file_name` 是相对当前图像目录的路径。需保证真实图像尺寸与 JSON 一致。当前训练数据管线不支持 `iscrowd=1` 的忽略区域，遇到时会明确报错。

请使用数据集官方划分（若有）并保持视频序列隔离，不能把同一段视频的相邻帧随机分入训练和测试。代码会阻止训练/验证集使用相同的真实图片路径，**无法自动识别改名复制图片或同一视频的不同帧**，序列划分仍须人工核验。只用验证集选 `best.pth`，测试集只用于最终报告。

数据变换固定为完整图像缩放到配置尺寸、训练时水平翻转及颜色扰动；没有裁剪、mosaic 或 letterbox。这样 `scale_xy=(input_W/original_W,input_H/original_H)` 能准确把 PTC 原图像素容差映射到网络输入。`boxes` 为变换后的归一化 `cxcywh`，额外返回 `orig_size=(H,W)`、`input_size=(H,W)`、`scale_xy=(Sx,Sy)`、`image_id`。

训练时会裁剪越界框并过滤无效框；COCO 评价按原始标注计算，非正尺寸 GT 会报错。因此正式实验前应清理异常标注，确保训练和评价的目标定义一致。

修改 `configs/base.yml` 中以下四个数据路径即可用于当前数据集：

```yaml
data:
  train_images: D:/Datasets/DUT_Anti_UAV/train/images
  train_annotations: D:/Datasets/DUT_Anti_UAV/annotations/train.json
  val_images: D:/Datasets/DUT_Anti_UAV/val/images
  val_annotations: D:/Datasets/DUT_Anti_UAV/annotations/val.json
```

这些只是路径格式示例，工程没有下载数据集。相对数据路径按执行命令时的工作目录解释；Windows 路径推荐使用正斜杠。

## 4. 训练和评估

推荐基线和所有消融使用同一个官方 COCO 初始化。开发机已下载并检查过此权重；新克隆的仓库不包含权重，需执行下载。下载入口取自随工程保存的官方 README：

```powershell
python tools/download_pretrained.py
```

得到 `weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth`。也可从 [官方模型列表](https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch#model-zoo) 手动下载。加载 COCO 权重时，80 类分类头和去噪类别嵌入与本工程的单类别维度不同，会明确记录跳过并重新初始化；主干、编码器、解码器其他权重必须匹配。新增 TBS 按近恒等方式初始化。官方 checkpoint 中保存的 `anchors` 和 `valid_mask` 在本工程动态重建，因此不加载这两个缓存。实测基线和完整模型均成功加载 527 个权重张量，报告见 `weights/initialization_check.json` 或打包副本 `verification/initialization_check.json`。`--weights` 开启新训练；`--resume` 恢复完整训练状态。

```powershell
# 原始基线
python train.py --config configs/baseline.yml --device cuda --weights weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output-dir outputs/DUT/baseline_seed0

# 完整 TPQ-DETR
python train.py --config configs/full.yml --device cuda --weights weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output-dir outputs/DUT/full_seed0

# 960 输入配置；基线比较时也必须改成同样输入尺寸和训练设置
python train.py --config configs/full_960.yml --device cuda --weights weights/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth --output-dir outputs/DUT/full960_seed0
```

不传 `--weights` 会随机初始化，适合管线检查；不能把它与使用预训练权重的对比模型混合比较。默认 640 输入、120 epoch、batch 4，960 配置先设 batch 2；这些是**待验证的起始设置**，不是已经调优的实验结论。显存允许时再增大 batch，所有同组模型保持相同训练协议。

正式训练输出 `resolved_config.json`、`run_metadata.json`、`metrics.jsonl`、`last.pth` 和验证 AP 最优的 `best.pth`，默认评估 EMA 权重。日志记录实际优化器更新数及 AMP 跳过数。AMP 初始缩放为 1024，避免随机初始化阶段较大的默认 scale 导致连续跳过更新。恢复仅支持 epoch 边界，要求模型、损失、数据和训练配置一致；GPU 位级完全复现未作保证。

```powershell
python train.py --config configs/full.yml --resume outputs/DUT/full_seed0/last.pth --output-dir outputs/DUT/full_seed0 --device cuda

# 显式选择测试集，避免把验证集结果当测试结果
python evaluate.py --config configs/full.yml --weights outputs/DUT/full_seed0/best.pth --images D:/Datasets/DUT_Anti_UAV/test/images --annotations D:/Datasets/DUT_Anti_UAV/annotations/test.json --output-dir outputs/DUT/full_seed0/test --device cuda

python predict.py --config configs/full.yml --weights outputs/DUT/full_seed0/best.pth --image D:/example_uav.jpg --output outputs/example_prediction.json --device cuda
```

`predict.py` 输出原图像素 `xywh` 框及分数 JSON。推理无需 GT，也不使用 NMS。若 RGB 转红外扩展仍使用三通道骨干，可将灰度图复制到三通道；真实红外实验的分割和训练配置必须另行记录。

## 5. 消融配置

| 配置 | TBS 残差 | WQC | 分类监督 | PTC |
|---|---|---|---|---|
| `baseline.yml` | — | — | 原始 VFL | — |
| `tbs.yml` | ✓ | — | VFL | — |
| `wqc.yml` | — | ✓ | VFL | — |
| `ptc.yml` | — | — | MAL | ✓ |
| `tbs_wqc.yml` | ✓ | ✓ | VFL | — |
| `tbs_ptc.yml` | ✓ | — | MAL | ✓ |
| `wqc_ptc.yml` | — | ✓ | MAL | ✓ |
| `full.yml` | ✓ | ✓ | MAL | ✓ |
| `mal_only.yml` | — | — | 严格 IoU MAL | — |
| `supervision_only.yml` | 只训练先验热图 | — | VFL | — |
| `full_mal_no_ptc.yml` | ✓ | ✓ | 严格 IoU MAL | — |
| `ptc_matching_only.yml` | ✓ | ✓ | MAL 严格质量 | 仅容差匹配 |
| `ptc_quality_only.yml` | ✓ | ✓ | MAL 容差质量 | 仅容差质量 |

当前稿件的 PTC 与 MAL 联用，直接比较 `ptc` 和原始 VFL 基线会同时改变分类损失。必须增加 `mal_only`，并比较 `full` 与 `full_mal_no_ptc`，才能区分 MAL 和像素容差本身的增益。WQC-only 使用先验预测头和热图监督，但不注入 C₃ 残差；`supervision_only` 用来检查热图辅助监督本身的作用。

## 6. 关键实现约定

**TBS。** `X=P₂(C₂)`，`L=Gaussian₅×₅,σ=1(X)`，`H=X−L`；`Z=P₃(C₃)` 双线性上采样到 X 的网格。先验头输入 `[X,L,|H|,Z]`。调制为 `X̃=X−α(1−M)⊙H+βM⊙H`，输出 `C̃₃=C₃+ηU(X̃)`。α、β、η 用 `0.5×sigmoid` 约束并初始化为 0.001。高斯使用反射填充。先验头具体选择 DW 3×3 → PW 1×1 → SiLU → 单通道 1×1；U 使用 DW 3×3/stride2 → PW 1×1。这些是本版代码对稿件未完全规定的细节所作的明确选择。

**热图。** 在网格像素中心采样，由 GT 框中心生成高斯目标，标准差为网格框宽/高的一半且至少 1；多目标取最大值。前景与背景损失分别按每张图的软权重总和归一化。GT 只监督预测头，不输入 WQC。

**WQC。** S₀ 为有效候选的 Top-K；保留前 K−Kᵣ，补偿仅从 stride-8 层且位于原始 S₀ 外的候选中选取。先验阈值默认 0.5，排序分数 `rᵢ=mᵢ(1−pᵢ)`，补偿候选每个不重叠 2×2 网格块至多一个。不足 Kᵣ 时按原始排序补回，保证恰好 K 个不同候选。默认 K=300、Kᵣ=60；并列分数按较小的展平索引优先。

WQC 定义在有效 anchor 池上并使用稳定排序；原始上游查询选择并未采用完全相同的无效候选过滤和并列规则。因此 Kᵣ=0 的 WQC 路径不承诺与原版逐位相同。严格原始基线使用 `use_wqc=false`，直接走官方选择函数，已做相同权重下输出一致性测试。

**PTC。** 默认容差 δ₀=1 个**原图像素**，根据每幅图实际 Sx、Sy 转换为输入坐标。仅平移质量计算中的参考 GT，保持其宽高，并保证 `qδ≥q₀`；偏移后的框不再裁剪到图像边缘。混合系数同时随输入目标尺寸和训练进度衰减，默认 `ρmax=0.5,s₀=16`，最后 20% 训练令 ρ=0。960 配置中的 s₀ 仍为 16 个输入像素，没有自动按分辨率放大。

`q̄=q₀+ρ(qδ−q₀)` 用于 MAL 正例质量和 Hungarian 匹配奖励。正例目标 `stopgrad(q̄^γ)`，负例按稿件公式使用可求导的 `p^γ` 权重（γ=2），不把该负例权重 detach。这一约定应在论文与所有 MAL 控制实验中保持一致。所有 L1/GIoU 始终针对原始 GT，去噪分支保留官方 VFL 与严格回归，不套用 PTC。

**训练配方。** 新训练器是便于复现原图像素容差的单 GPU 管线，采用 AdamW、warmup/cosine、EMA 和明确的图像变换。基线网络与原始 VFL 损失来自官方，但本工程训练增强和调度不是官方 COCO 训练配方的完整复刻。应在三个 UAV 数据集上用本管线重新训练基线，不能用官方 COCO AP 代替。

## 7. 指标与验证范围

评价输出百分数形式的 AP（IoU 0.50:0.95）、AP50、AP75、APs/APm/APl、AR100、P、R、F1，以及 TP/FP/FN。单类别时 AP 与常说的 mAP 数值相同。标准 COCO `maxDets=[1,10,100]`；未出现的尺寸分组输出 `null`。AP 输入不使用 P/R 的置信度过滤，按分数保留每幅图最多 100 个框；P/R/F₁ 默认阈值 confidence=0.25、IoU=0.5。跨模型应统一阈值或统一仅用验证集选阈值的方案。

没有实现数据集专属 tracking score、视频轨迹关联或 Anti-UAV 官方跟踪评估协议；本工程是逐帧**目标检测**。复杂度比较需统一输入、算子覆盖规则及模型融合状态，FPS 则必须在相同设备与推理设置下另行实测，不能从 FLOPs 推算。

参数统计可执行：

```powershell
python tools/model_info.py
```

本版单类别未融合模型参数总数：基线 **20,083,028（20.083028 M）**；完整方法 **20,123,160（20.123160 M）**；增加 **40,132**。这包含仅训练使用的 512 个去噪嵌入参数。PTC 本身不增加推理参数。该数字对应本工程配置，不能沿用先前稿件中的占位参数或其他 RT-DETR 实现的数字。

### 实测计算量

```powershell
python tools/profile_complexity.py --sizes 640 960
```

| 模型 | Params (M) | FLOPs @640×640 (G) | FLOPs @960×960 (G) |
|---|---:|---:|---:|
| RT-DETRv2-S 基线 | 20.083028 | 61.1359232 | 134.9912832 |
| TPQ-DETR 完整模型 | 20.123160 | 62.6047488 | 138.2961408 |

口径为单张图、FP32、eval、未做 RepVGG 重参数化或 Conv/BN 融合，1 MAC=2 FLOPs。使用 PyTorch `FlopCounterMode` 统计卷积、线性层及注意力矩阵乘法，包含 TBS 的函数式高斯卷积；不计偏置、归一化、激活、逐元素操作、插值/网格采样、WQC 排序索引和数据移动。因此是明确算子范围内的主要浮点计算量，不是所有算子指令或推理延迟的测量。

计数时显式使用 math SDPA，防止 CPU fused attention 在当前 PyTorch 计数器中被漏计；640 结果已与 GPU 计数独立核对。详细逐算子结果和未计数算子记录见 `verification/complexity_report.json`。PTC 与去噪训练分支不参与此推理 FLOPs。发布表格应让所有比较模型使用同一计数和融合口径，不要直接混用文献中的已部署 FLOPs。

复核命令：

```powershell
python -m unittest discover -s tests -v
python tools/smoke_train.py --device cuda
python tools/verify_full_model.py --device cuda
```

交付时 **78 项测试全部通过**，覆盖 TBS 梯度与热图、WQC 固定预算/有效候选/去重/CPU-CUDA一致性、PTC 几何和课程、原始 criterion 等价、严格回归、原始去噪监督、空 GT、COCO 指标、训练/验证路径隔离与 checkpoint 状态。

`smoke_train.py` 临时生成 4 张合成图（含负帧），严格检查两次实际优化器更新，随后重新加载 checkpoint 并评估。它为管线验证有意使用相同合成数据，相关 AP **无实验意义**；`--max-steps` 会明确把运行标记为 smoke。测试权重自动删除，只保留小型检查报告。`verify_full_model.py` 另外用完整 256 维、3 层 decoder、300 queries、100 denoising 的 640 输入配置检查 AMP 前向、损失、反向及一次参数更新。报告位于 `outputs/smoke/`，打包副本位于 `verification/`。

此版本没有真实数据集训练结果，没有 ONNX/TensorRT 部署验证，也没有验证创新性或性能优于已有方法。接下来应先核验 COCO 转换和序列划分，再分别训练基线、完整模型及控制消融，填写论文实验数据。

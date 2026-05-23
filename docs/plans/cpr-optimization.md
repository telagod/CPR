# CPR 优化 & 轻量化 & 基准超越 实施计划

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** 在保持/超越 CPR 原论文 MVTec AD 指标的前提下，大幅降低模型体积和推理延迟。

**原论文指标 (MVTec AD, DenseNet201 backbone):**
- Image AUROC: 99.5%
- Pixel AUROC: 98.2%
- PRO: 95.8%
- 推理速度: < 1ms (局部检索部分)

**Architecture:** 替换重骨干 → 轻量化 LRB → 增强训练策略 → 推理加速

**Tech Stack:** PyTorch, timm, FAISS, ONNX Runtime, torch.compile

---

## 优先级排序逻辑

按 **收益/成本比** 排序：
1. 先做**不改架构就能提升**的（训练策略、数据增强）— 零风险高收益
2. 再做**轻量化**（换骨干、压缩 LRB）— 核心目标
3. 最后做**推理工程优化**（量化、编译、FAISS）— 锦上添花

---

## Phase 0: 环境搭建 & 基线复现 [必须先做]

### Task 0.1: 安装依赖 & 下载数据

**Objective:** 搭建可运行环境

**Steps:**
```bash
cd /home/dapao/CPR
pip install -r requirements.txt

# 下载 MVTec AD (~4.9GB)
mkdir -p data
cd data
wget https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz
tar -xf mvtec_anomaly_detection.tar.xz -C mvtec/

# 下载 DTD (~600MB)
wget https://thor.robots.ox.ac.uk/datasets/dtd/dtd-r1.0.1.tar.gz
tar -xf dtd-r1.0.1.tar.gz
```

### Task 0.2: 生成预处理数据

```bash
python tools/generate_foreground.py
python tools/generate_retrieval.py
python tools/generate_synthetic_data.py -fd log/foreground_mvtec_DenseNet_features.denseblock1_320
```

### Task 0.3: 训练原始基线 & 记录指标

```bash
bash train.sh
```

记录 15 个类别的 image-auc / pixel-auc / pro / ap，作为对比基准。

---

## Phase 1: 训练策略增强 [高优先 — 不改架构，纯提升]

### Task 1.1: Hard Negative Mining

**Objective:** 当前负样本随机采样，大量"简单负样本"浪费梯度。改为在线难例挖掘。

**Files:**
- Modify: `train.py:56-63` (ContrastiveLoss)

**方案:** 在 ContrastiveLoss 中，对 negative pairs 按 cosine similarity 排序，只取 top-K 最难的（similarity 最高的负样本）反传梯度。

```python
class ContrastiveLoss(nn.Module):
    def __init__(self, p_alpha=0.8, n_alpha=-0.2, exponent=1, hard_ratio=0.5):
        super().__init__()
        self.p_alpha = p_alpha
        self.n_alpha = n_alpha
        self.exponent = exponent
        self.hard_ratio = hard_ratio  # 只保留最难的 50%

    def forward(self, query_features, ref_features,
                query_positive_points, ref_positive_points, positive_weight,
                query_negative_points, ref_negative_points, negative_weight):
        # positive loss — 不变
        qpd = F.grid_sample(query_features, query_positive_points[:,:,None], align_corners=False)[:,:,:,0]
        rpd = F.grid_sample(ref_features, ref_positive_points[:,:,None], align_corners=False)[:,:,:,0]
        pos_loss = torch.pow(
            torch.clamp(self.p_alpha - F.cosine_similarity(qpd, rpd), min=0) * positive_weight,
            self.exponent
        ).sum() / max(1, (positive_weight > 0).sum())

        # negative loss — hard mining
        qnd = F.grid_sample(query_features, query_negative_points[:,:,None], align_corners=False)[:,:,:,0]
        rnd = F.grid_sample(ref_features, ref_negative_points[:,:,None], align_corners=False)[:,:,:,0]
        neg_sim = F.cosine_similarity(qnd, rnd)
        neg_losses = torch.clamp(neg_sim - self.n_alpha, min=0) * negative_weight

        # 只保留 top hard_ratio 的负样本
        k = max(1, int(neg_losses.shape[1] * self.hard_ratio))
        neg_losses, _ = neg_losses.topk(k, dim=1)
        neg_loss = torch.pow(neg_losses, self.exponent).sum() / max(1, k * neg_losses.shape[0])

        return pos_loss, neg_loss
```

**预期收益:** pixel-auc +0.2~0.5%，对难样本区分更精准

### Task 1.2: 学习率调度 — Cosine Annealing + Warmup

**Objective:** 原代码固定 lr=1e-3，加入 warmup + cosine decay 更稳定

**Files:**
- Modify: `train.py:114-122`

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-2)
warmup = LinearLR(optimizer, start_factor=0.01, total_iters=1000)
cosine = CosineAnnealingLR(optimizer, T_max=args.steps - 1000, eta_min=1e-6)
scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[1000])

# 在训练循环中每步调用
scheduler.step()
```

**预期收益:** 训练更稳定，最终指标 +0.1~0.3%

### Task 1.3: 更强的合成异常生成

**Objective:** 当前仅用 DTD 纹理 + Perlin 噪声。加入 CutPaste / DRAEM 风格的异常生成。

**Files:**
- Modify: `tools/generate_synthetic_data.py`
- Create: `libs/anomaly_generator.py`

**方案:**
- CutPaste: 从同类正常图中随机裁剪 patch 贴到随机位置
- Bézier 曲线 mask: 比 Perlin 更接近真实缺陷形状
- 颜色抖动 + 模糊混合: 让合成缺陷更自然

**预期收益:** image-auc +0.2%, pixel-auc +0.3~0.8%（合成数据质量对检测影响很大）

### Task 1.4: 多尺度特征融合改进

**Objective:** 当前 test.py 中多尺度分数直接 `sum`。改为可学习加权或注意力融合。

**Files:**
- Modify: `test.py:96` — `score = torch.stack(scores).sum(0)`
- Create: `models/fusion.py`

**方案 (简单有效):** 学习每个尺度的权重
```python
# 在 CPR 模型中加一个可学习的 scale weight
self.scale_weights = nn.Parameter(torch.ones(len(layers)))

# 推理时
weights = F.softmax(self.scale_weights, dim=0)
score = sum(w * s for w, s in zip(weights, scores))
```

**预期收益:** pro +0.3~0.5%

---

## Phase 2: 轻量化 [核心目标]

### Task 2.1: 骨干网络替换 — MobileNetV3-Large

**Objective:** DenseNet201 (20M params) → MobileNetV3-Large (5.4M) 或 EfficientNet-B0 (5.3M)

**Files:**
- Modify: `models/__init__.py`

**方案:** 代码已支持 EfficientNet 和 ResNet，扩展添加 MobileNetV3：

```python
from torchvision.models import mobilenet_v3_large, mobilenet_v3_small

class MobileNetV3(BaseModel):
    def __init__(self, layers=['features.4', 'features.7'],
                 backbone_name='mobilenet_v3_large', **kwargs):
        super().__init__(layers, backbone_name, **kwargs)

    def load_backbone(self):
        if self.backbone_name == 'mobilenet_v3_large':
            return mobilenet_v3_large(pretrained=True)
        return mobilenet_v3_small(pretrained=True)

MODEL_INFOS['MobileNetV3'] = {
    'layers': ['features.4', 'features.7'],
    'cls': MobileNetV3,
    'scales': [4, 8]
}
```

**对比实验矩阵:**

| Backbone | Params | FLOPs | 预期 Image-AUC |
|----------|--------|-------|----------------|
| DenseNet201 (原) | 20M | ~4.3G | 99.5% |
| EfficientNet-B0 | 5.3M | ~0.4G | ~99.0% |
| MobileNetV3-Large | 5.4M | ~0.2G | ~98.8% |
| MobileNetV3-Small | 2.5M | ~0.06G | ~98.0% |
| ConvNeXt-Tiny (timm) | 28M | ~4.5G | ~99.6% |

**策略:** 先跑 EfficientNet-B0 (代码已有)，再加 MobileNetV3，对比选最优。

### Task 2.2: LRB 轻量化 — Depthwise Separable Convolution

**Objective:** 当前 LRB 用 Inception 模块 (多分支 + 大量标准卷积)，替换为深度可分离卷积。

**Files:**
- Modify: `models/__init__.py:129-167`

```python
class LightweightLRB(nn.Module):
    """Depthwise separable conv 替换 Inception"""
    def __init__(self, in_channels_list, out_channels_list):
        super().__init__()
        self.in_channels_list = in_channels_list
        self.out_channels_list = out_channels_list
        self.conv = nn.ModuleList([
            nn.Sequential(
                # Depthwise
                nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch),
                nn.BatchNorm2d(in_ch),
                nn.ReLU6(inplace=True),
                # Pointwise
                nn.Conv2d(in_ch, out_ch, 1),
                nn.BatchNorm2d(out_ch),
            ) for in_ch, out_ch in zip(in_channels_list, out_channels_list)
        ])

    def forward(self, xs):
        return [layer(x) for x, layer in zip(xs, self.conv)]
```

**预期:**
- 参数量减少 ~60%
- 推理加速 ~2x
- 精度下降 < 0.5%（需实验验证）

### Task 2.3: 输出维度压缩 384 → 128

**Objective:** 减小特征维度，加速检索

**Files:**
- Modify: `models/__init__.py:188` — `output_dim` 参数
- Modify: `train.py` — 传参

**对比实验:** 384 / 256 / 128 / 64，找精度-速度平衡点

### Task 2.4: 输入分辨率实验 320 → 256

**Objective:** 分辨率降低意味着 FLOPs 大约降低 (256/320)² ≈ 64%

**Files:**
- Modify: 训练/测试脚本的 `--resize` 参数

**风险:** 小缺陷可能丢失细节。需要对 texture vs object 类别分别评估。

---

## Phase 3: 推理工程优化 [锦上添花]

### Task 3.1: FAISS 加速 kNN 检索

**Objective:** 暴力 cosine kNN → FAISS IndexFlatIP / IVF

**Files:**
- Create: `libs/faiss_retrieval.py`
- Modify: `test.py` — 检索部分

```python
import faiss

def build_faiss_index(features, nprobe=8):
    d = features.shape[1]
    index = faiss.IndexFlatIP(d)  # inner product = cosine (已归一化)
    faiss.normalize_L2(features)
    index.add(features)
    return index
```

### Task 3.2: FP16 推理 + torch.compile

**Files:**
- Modify: `test.py`

```python
model = model.half()
model = torch.compile(model, mode='reduce-overhead')
```

### Task 3.3: ONNX 导出 + ONNXRuntime 推理

**Objective:** 部署友好，进一步加速

**Files:**
- Create: `tools/export_onnx.py`
- Create: `tools/inference_onnx.py`

### Task 3.4: TensorRT 量化 (INT8)

**Objective:** 极致推理速度，适合工业部署

**Files:**
- Create: `tools/export_tensorrt.py`

---

## Phase 4: 超越基准的进阶策略 [如果 Phase 1-3 还不够]

### Task 4.1: 知识蒸馏 — DenseNet201 → 轻量模型

**Objective:** 用原始 DenseNet201 CPR 作为教师，蒸馏到轻量学生模型

**Files:**
- Create: `train_distill.py`

**方案:** Feature-level distillation，让轻量骨干的中间特征 逼近 DenseNet201 的特征分布。

### Task 4.2: 可学习前景估计模块

**Objective:** 当前 FEB 用 KMeans+LDA 固定权重。改为可学习的轻量分割 head，端到端训练。

### Task 4.3: 测试时增强 (TTA)

**Objective:** 多次翻转/旋转输入，取平均分数

```python
def tta_predict(model, image):
    scores = []
    for flip in [False, True]:
        img = torch.flip(image, [3]) if flip else image
        score = predict(model, img)
        if flip: score = torch.flip(score, [1])
        scores.append(score)
    return torch.stack(scores).mean(0)
```

**预期:** +0.1~0.3%，推理时间 x2（按需使用）

### Task 4.4: 自监督预训练骨干 (DINO/MAE)

**Objective:** 用 DINO v2 等自监督预训练的 ViT-S 替代 ImageNet 分类预训练的 CNN

**风险较高，但潜在收益大：** 自监督特征对异常检测通常更好。

---

## 实验跟踪矩阵

| 实验 | Backbone | LRB | Dim | Res | 策略 | Params | Image-AUC | Pixel-AUC | PRO | 推理ms |
|------|----------|-----|-----|-----|------|--------|-----------|-----------|-----|--------|
| 基线 | DenseNet201 | Inception | 384 | 320 | 原始 | ~20M | 99.5 | 98.2 | 95.8 | <1 |
| A | DenseNet201 | Inception | 384 | 320 | +HNM+LRSched | ~20M | ? | ? | ? | <1 |
| B | EffNet-B0 | Inception | 384 | 320 | 原始 | ~5M | ? | ? | ? | ? |
| C | MobNetV3-L | DSConv | 128 | 256 | +HNM+LRSched | ~3M | ? | ? | ? | ? |
| D | MobNetV3-S | DSConv | 128 | 256 | +所有优化 | ~1.5M | ? | ? | ? | ? |

---

## 执行顺序总结

```
Phase 0 (基线)    ████░░░░░░  必须先跑通
Phase 1 (策略)    ██████░░░░  高收益低风险，先做
Phase 2 (轻量化)  ████████░░  核心目标
Phase 3 (工程)    ██████████  部署优化
Phase 4 (进阶)    ██████████  按需补充
```

**每个 Phase 结束后都要跑完整评估，填充实验矩阵，决定是否继续。**

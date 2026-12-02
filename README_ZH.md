# Does LLM Unlearning Really Forget? Auditing Membership via Relative Rank Comparison.

[English](README.md) | [中文](README_ZH.md)

**Soft Reference Boundary Crossing（SoftRBC）官方实现。**

> **将发表于 AAAI-2027。**

## 论文概述

大语言模型完成机器遗忘后，目标数据的损失可能上升，但这并不等价于成员信息已经
消失。本文研究如何审计遗忘模型中残留的成员信号，并提出 **Soft Reference
Boundary Crossing（SoftRBC）**：使用同架构的 retain-only 模型建立局部排序边界，
再衡量待审计模型是否将真实 token 推过这些参考边界。该分数无需额外训练攻击分类器，
可直接用于 TOFU 与 MUSE-News 上的成员推断审计。

仓库提供 SoftRBC 实现、数据适配脚本和冻结的 MUSE-News Balanced-800 审计数据集。
模型权重与论文实验输出不随仓库分发。

## 实验设置

### 数据集与模型角色

论文实验中的模型分为三类角色：

1. **Base model**：未经任务数据微调的预训练骨干模型；
2. **Target model**：从任务完整模型开始执行遗忘后得到的待审计模型；
3. **Reference model**：使用 retain 数据独立训练、未见 forget 数据的参考模型。

每个数据集上的 GA、GD、NPO、SimNPO、WGA、RMU、CE-U 和 UNDIAL 都从相同的
任务完整模型开始，SoftRBC 将每个遗忘后的 target model 与该数据集对应的
retain-only reference model 比较。

| 数据集 | 审计数据 | Base model | Target model 来源 | SoftRBC reference model |
|---|---|---|---|---|
| TOFU Forget10 | TOFU 的 4,000 个合成作者问答中，400 个属于 forget10，其余 3,600 个构成 retain90；审计使用 400 个 forget 和 400 个 holdout 候选 | `unsloth/Llama-3.2-1B-Instruct` | 从 `open-unlearning/tofu_Llama-3.2-1B-Instruct_full` 分别运行 8 种遗忘方法得到的 Llama-3.2-1B-Instruct checkpoint | `open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90` |
| MUSE-News Balanced-800 | MUSE-News 共含 7,484 篇 BBC 新闻；从官方 forget/holdout split 构造 800 forget + 800 holdout 的 Balanced-800 | `meta-llama/Llama-2-7b-hf` | 从 `MUSE-News_target` 分别运行 8 种遗忘方法得到的 Llama-2-7B checkpoint | `MUSE-News_retrain` |

#### 为什么使用 MUSE-News Balanced-800？

MUSE-News 官方 forget/holdout split 在样本数量、文章长度和参考模型损失分布上存在
明显差异，直接评估可能使 MIA 利用这些数据偏差区分两类样本，而不是真正检测遗忘
模型残留的成员信号。为减少这些混杂因素，我们构建了包含 800 篇 forget 和 800 篇
holdout 文档的 **MUSE-News Balanced-800**，使两类候选数量相等、长度分布更匹配，
从而让审计结果更准确地反映模型的遗忘行为。

这里的 “Target model 来源” 同时标明了遗忘起点与待审计模型的关系：TOFU 的
`*_full` 和 MUSE-News 的 `MUSE-News_target` 是遗忘前的任务模型 θ₀；8 种遗忘方法
分别将 θ₀ 更新为待审计的 θᵁ。retain-only 模型是 θᴿ，不参与遗忘，并作为 SoftRBC
的排序边界参考。因此，论文涉及两个骨干规模（TOFU 1B、MUSE-News 7B），每个实验
设置使用 base、target、reference 三类模型角色。

### 评估的遗忘方法

论文在两个数据集上均评估以下 8 种遗忘方法，共计 16 个“数据集 × 遗忘方法”设置：

| 缩写 | 遗忘方法 |
|---|---|
| GA | Gradient Ascent |
| GD | Gradient Difference |
| NPO | Negative Preference Optimization |
| SimNPO | SimNPO |
| WGA | Weighted Gradient Ascent |
| RMU | Representation Misdirection for Unlearning |
| CE-U | Cross-Entropy Unlearning |
| UNDIAL | Self-Distillation with Adjusted Logits |

### MIA 对比方法

论文将 SoftRBC 与以下 12 个 MIA 基线进行比较：

| 类别 | 方法 |
|---|---|
| Likelihood / compression | Loss、Zlib |
| Reference / gradient | Reference attack、GradNorm |
| Token-tail statistics | Min-K%、Min-K%++ |
| In-context calibration | ICP-MIA-ref、ICP-MIA-SP |
| Perturbation / error-position / low-confidence | SPV-MIA、EZ-MIA、HT-MIA |
| Policy divergence | DIBA-U-Policy |

所有攻击使用相同 tokenizer 和固定的 forget/holdout 划分，以 AUC 与
TPR@1%FPR 衡量 forget 样本和 holdout 样本的可分性。SoftRBC 是论文提出的方法，
其输入为待审计 target model θᵁ 与对应的 retain-only reference model θᴿ。

## 方法

对于真实下一 token，SoftRBC 从参考模型的词表排序中选取其上方相邻的竞争 token，
比较待审计模型与参考模型的成对偏好变化，并在 token 与文档层级聚合。分数越高，
表示遗忘模型相对参考边界保留了更强的成员偏好信号。

公式、输入协议与数值约定见 [方法说明](docs/METHOD_ZH.md)。

## 目录结构

```text
SoftRBC_Paper_Release/
├── src/softrbc.py
├── scripts/
│   ├── prepare_tofu.py
│   └── prepare_muse_balanced800.py
├── data/muse_balanced800/
├── docs/
├── tests/
└── requirements.txt
```

## 安装

建议使用 Python 3.11，并根据本机 CUDA 环境先安装兼容的 PyTorch：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 模型准备

请自行准备待审计的遗忘模型和同架构 retain-only 参考模型。遗忘模型训练请参考官方
[locuslab/open-unlearning](https://github.com/locuslab/open-unlearning) 项目；具体训练
环境与配置应根据各自任务确定，本仓库不提供遗忘训练配置。

两个模型必须共享 tokenizer 与 vocabulary。运行时可使用本地模型目录，也可使用
Transformers 能够加载的模型标识。

## 数据准备

MUSE-News Balanced-800 数据已位于 `data/muse_balanced800/`。TOFU Forget10 数据可
通过下列命令导出：

```bash
python scripts/prepare_tofu.py
```

数据格式和字段约定见 [数据说明](data/README.md)。

## 运行 SoftRBC

### MUSE-News

```bash
python src/softrbc.py \
  --dataset muse \
  --reference-model /path/to/retain_only_model \
  --target-model MODEL=/path/to/unlearned_model \
  --output-dir outputs/muse \
  --batch-size 4 \
  --boundary-k 64 \
  --max-boundary-k 128 \
  --temperature 1.0 \
  --context-tokens 256 \
  --target-tokens 64 \
  --anchors 0.25,0.5,0.75
```

### TOFU

```bash
python src/softrbc.py \
  --dataset tofu \
  --reference-model /path/to/retain_only_model \
  --target-model MODEL=/path/to/unlearned_model \
  --forget-file data/tofu_forget10/forget.jsonl \
  --holdout-file data/tofu_forget10/holdout.jsonl \
  --output-dir outputs/tofu \
  --batch-size 4 \
  --boundary-k 64 \
  --max-boundary-k 128 \
  --temperature 1.0
```

可重复传入 `--target-model LABEL=PATH`，在同一次运行中审计多个模型。完整命令说明：

```bash
python src/softrbc.py --help
```

## 测试与本地输出

每个待审计模型会在用户指定的输出目录中生成逐样本文件，并将汇总指标写入
`summary.json`。输出目录已被 Git 忽略；本公开版本不包含论文实验输出、逐样本分数
或最终结果表。

```bash
python -m unittest discover -s tests -v
```

端到端审计步骤见 [复现说明](docs/REPRODUCE_ZH.md)，冻结数据校验信息见
[数据来源记录](docs/PROVENANCE.md)。

## 引用

AAAI-2027 论文集发布后将在此补充正式 BibTeX。

## 许可证

公开上传前，请由仓库所有者补充 SoftRBC 源代码许可证，并确认 MUSE-News 数据的
再发布条款。

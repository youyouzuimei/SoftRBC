# SoftRBC 复现说明

以下命令均从仓库根目录执行。模型权重不随代码包分发。

## 一、安装环境

根据本机 CUDA 环境安装兼容的 PyTorch，然后安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 二、准备模型

运行 SoftRBC 需要：

- 待审计的遗忘模型；
- 同架构、同 tokenizer、同 vocabulary 的 retain-only 参考模型。

模型可以是本地目录，也可以是 Transformers 能够加载的模型标识。参考模型负责定义
局部 token 排序边界，因此不能用不同架构或不同词表的模型替代。

## 三、准备数据

MUSE-News Balanced-800 已放在 `data/muse_balanced800/`，可直接运行审计。

TOFU Forget10 数据通过下列命令准备：

```bash
python scripts/prepare_tofu.py
```

脚本生成 `data/tofu_forget10/forget.jsonl` 与
`data/tofu_forget10/holdout.jsonl`。

## 四、运行 SoftRBC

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

多个模型可通过重复 `--target-model LABEL=PATH` 依次审计。

## 五、检查输出

每个 `<LABEL>.json` 包含配置、指标与逐文档 SoftRBC 分数，`summary.json` 汇总当前
运行的全部模型。审查时建议确认：

- reference 与 target 使用相同 tokenizer 和 vocabulary；
- forget 与 holdout 文件对应正确；
- `direction` 为 `higher_is_member`；
- 文档数量和有效 span 数量符合数据协议。

核心公式和聚合行为可通过单元测试检查：

```bash
python -m unittest discover -s tests -v
```

# SoftRBC 论文方法说明

## 威胁模型

审计者可读取待审计遗忘模型 `U` 和同架构 retain-only 参考模型 `R` 的完整
logits。成员类是 forget/former-member，非成员类是 holdout。参考模型只由
retain 数据训练；SoftRBC 不需要原始 full 模型，也不在成员标签上训练分类器。

## 固定分数

在目标位置 `t`，真实下一 token 为 `y_t`。先在参考模型中按 logit 严格排序：

```text
rank_R(y_t) = 1 + count_v[z_R(v) > z_R(y_t)]
```

`B_t` 是参考排序中紧邻 `y_t` 上方的至多 `K` 个 token。对每个竞争者 `v`：

```text
p_R = sigmoid((z_R(y_t) - z_R(v)) / tau)
p_U = sigmoid((z_U(y_t) - z_U(v)) / tau)
delta_t(v) = max(0, p_U - p_R)
```

token 分数先对 `B_t` 求均值，再对有效目标 token 求均值。若真实 token 在参考
模型中已经是 top-1，则该位置没有上方边界，不进入分母。论文固定参数为：

```text
K = 64
tau = 1.0
```

较高的 SoftRBC 表示目标 token 相对参考边界获得更强的向上偏好增益，因此主
实验方向固定为 `higher_is_member`。

## 两套输入协议

MUSE-News：文章不加 special token，在全文 25%、50%、75% 三个 anchor 处取
最多 256 个 context token 和 64 个 target token。context 少于 32 或 target
少于 16 的窗口丢弃。先得到 span 分数，再对同一文章的有效 span 取均值。

TOFU：输入是 `Question: {question}\nAnswer:`，gold answer 是唯一目标区间，
不在 question token 上计分，也不插入额外 special token。prompt 至少 8 token、
answer 至少 4 token。

## 数值约定

- 模型 forward 在 CUDA 上默认 BF16；margin、sigmoid 与归约转为 FP32。
- 相同 logit 不算“位于上方”；精确并列保留 `torch.topk` 的顺序。
- span 没有任何有效边界 token 时分数为 0。
- 指标同时保存原始 AUC、方向与 oriented AUC。

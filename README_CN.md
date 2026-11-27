# HomeoSleep-Brain

面向 `Qwen/Qwen3.5` 的无 RAG 纯权重持续学习框架：内稳态自主睡眠、两步思维链跨域巩固、Gated DeltaNet 快权重分区与内感受驱动的元超参自适应。

[English](./README.md) | [简体中文](./README_CN.md)

<p align="center">
  <img src="assets/multi_seed_errorbars.png" alt="3-Seed 统计汇总图" width="96%" />
</p>

## 简介

目前大模型的记忆扩展通常依赖外部检索（RAG / 长上下文），而直接持续微调又容易引发灾难性遗忘。本仓库实现了一套纯权重更新的双轨持续学习闭环，可在单张免费 Google Colab T4（15 GB 显存）上完整复现（`Qwen/Qwen3.5-2B` 4-bit NF4 + `fp16` 峰值显存约 3.2 GB）：

- **双轨 LoRA 功能分区：** 短期快权重 `Fast-LoRA` 专门挂载在 Qwen3.5 原生的 90 层 `linear_attn`（Gated DeltaNet）上，负责低扰动瞬时吸收；长期慢权重 `Slow-LoRA` 挂载在语言主干（`all_backbone`，186 层）负责稳定存储。
- **内稳态疲劳入睡：** 睡眠由内部认知疲劳度（快权重范数饱和度、惊奇度指数滑动平均、梯度冲突度）触发，而非固定步数定时执行。
- **NREM 蒸馏 + 两步思维链 REM 巩固：** NREM 阶段在显存中仅保留单份底座，通过切换 `slow+fast`（无梯度教师）与 `slow_only`（学生）完成 KL+CE 蒸馏与通用锚点正则，随后将 `Fast-LoRA` 归零；REM 阶段基于无监督词面重叠配对已巩固事实，生成 4 行因果思维链，并经由桥接连续性检查与双次独立反向忠实度校验过滤后回放训练。
- **元内稳态自适应（v0.3）：** 每次睡醒后，带 PD 阻尼的控制器仅根据内部遥测信号自主更新四项生理参数——疲劳阈值 $\theta_{\text{fatigue}}$、锚点保护权重 $\lambda_{\text{KL}}$、NREM 巩固轮数 $N_{\text{nrem}}$ 和 REM 采样温度 $T_{\text{dream}}$，全程不接触测试集。

---

## 实验结果

所有评测均在严格 Zero-Context（无 RAG、无上下文拼接）下完成。通用能力保留率采用 50 道四选一 MCQ 的前向 Log-Likelihood 评分，经单元测试确认与 40 条 NREM 锚点样本零重叠，避免生成式格式匹配带来的偏差。

### 1. 恶劣初值下的元内稳态自适应（3 颗种子：`42, 137, 2026`）

两组均采用相同的 `Qwen/Qwen3.5-2B`（4-bit NF4）分区架构（`Fast-LoRA = deltanet_only`，`Slow-LoRA = all_backbone`），从同一组人为设定的劣化初始参数 $\phi_0 = (\theta_{\text{fatigue}}=0.85,\; \lambda_{\text{KL}}=0.05,\; N_{\text{nrem}}=4,\; T_{\text{dream}}=1.05)$ 出发，在 130 步突发流（`max_sleep_cycles = 6`）下对比：

| 方法（`Qwen/Qwen3.5-2B` 4-bit，`n=3`） | Direct Recall (70题) | Cross-Domain (35题) | Retention MCQ (50题) | 断链率 (`inc`) | 终态 $\phi_T = (\theta,\; \lambda_{\text{KL}},\; N_{\text{nrem}},\; T_{\text{dream}})$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 静态对照组（固定 $\phi_0$） | 60.00 ± 8.92% | 27.62 ± 4.36% | 81.33 ± 3.06% | 8.80 ± 4.88% | (0.85, 0.05, 4.0, 1.05) |
| Meta-HomeoSleep (v0.3) | **69.52 ± 3.60%** | **38.10 ± 3.30%** | **81.33 ± 6.11%** | **4.63 ± 4.24%** | (0.74±0.03, 0.08±0.06, 7.33±1.15, 0.51±0.14) |
| 差值 | +9.52 pp | +10.48 pp | 0.00 pp | -4.17 pp | — |

<p align="center">
  <img src="assets/meta_phi_evolution.png" alt="生理参数跨周期演化曲线" width="90%" />
</p>

在全部三颗种子上，Meta-HomeoSleep 在 Direct Recall 与 Cross-Domain 指标上均高于静态对照组，同时 Retention MCQ 均值保持持平（81.33%）。其中 `seed=42` 与 `seed=2026` 的 Cross-Domain 准确率达到 40.00%（14/35）。

### 2. Qwen3.5 层位消融：Gated DeltaNet vs. MLP 快权重（3 颗种子：`42, 137, 2026`）

固定 `Slow-LoRA`（`all_backbone`）与 5 次睡眠预算，在 `Qwen/Qwen3.5-0.8B`（`fp16`）上对比将 `Fast-LoRA` 单独挂载到 `linear_attn`（Gated DeltaNet）或 `mlp` 层的效果：

| Fast-LoRA 目标层（`Qwen/Qwen3.5-0.8B` fp16，`n=3`） | 层数 / 参数量 | Wake 惊奇度降幅 | Direct Recall (70题) | Retention MCQ (50题) |
| :--- | :---: | :---: | :---: | :---: |
| `deltanet_only` (`linear_attn`) | 90 / 4.43M | 96.05 ± 0.17% | **68.57 ± 4.29%** | **63.33 ± 12.22%** |
| `mlp_only` (`mlp`) | 72 / 5.31M | 99.14 ± 0.14% | 64.28 ± 7.96% | 62.00 ± 5.29% |

<p align="center">
  <img src="assets/deltanet_vs_mlp_ablation.png" alt="DeltaNet 与 MLP 快权重消融对比" width="90%" />
</p>

`deltanet_only` 在快权重参数量比 `mlp_only` 少 16.5% 的情况下，三颗种子平均 Direct Recall（+4.29 pp）和 Retention（+1.33 pp）均更高，`FastNorm` 幅度更小（约 0.65 vs. 0.98），且 Direct Recall 跨种子标准差降低近一半（4.29% vs. 7.96%，`mlp_only` 在 `seed=42` 上曾跌至 55.71%）。

### 3. 突发数据流等预算睡眠分配（`Qwen/Qwen3.5-2B` 4-bit，`max_sleep_cycles = 5`）

130 步输入流由两段高密度新事实（`Step 1–30` 与 `91–130`）和中间 60 步重复已知内容（`Step 31–90`）组成。在相同 5 次睡眠预算下（`seed=42`），固定间隔睡眠在平静段消耗了 2 次配额（348.75 秒），而内稳态调度在 60 步平静段保持全程清醒：

| 实验组（`max_sleep_cycles = 5`，`seed=42`） | Direct Recall (70题) | Cross-Domain (35题) | Retention MCQ (50题) | 平静段浪费次数 |
| :--- | :---: | :---: | :---: | :---: |
| Baseline A（冻结 `Qwen3.5-2B`） | 0.00% | 0.00% | 82.0% | — |
| Baseline B（在线持续 LoRA 微调） | 25.71% | 8.57% | 30.0% | — |
| Baseline C（固定步数 Wake+NREM） | 80.00% | 25.71% | 70.0% | 2 / 5 |
| Ours Full（HomeoSleep + 两步 CoT REM） | **82.86%** | **34.29%** | **70.0%** | **0 / 5** |

<p align="center">
  <img src="assets/bursty_stream_sleep_allocation.png" alt="突发流睡眠分配时序图" width="92%" />
</p>

---

## 方法流程

1. **清醒期 Wake：** 计算输入事实惊奇度 $S_t = \text{CE}(x_t)$，超过阈值时更新 90 层 DeltaNet 上的 `Fast-LoRA`，并累加认知疲劳度 $F_t = \alpha \cdot \text{norm\_sat}(\text{FastLoRA}) + \beta \cdot \text{EMA}(S_t) + \gamma \cdot \text{grad\_conflict}$。
2. **NREM 巩固：** 当 $F_t \ge \theta_{\text{fatigue}}$ 时触发睡眠，以 `slow+fast`（`no_grad`）为教师、`slow_only` 为学生对短期缓冲池执行 KL+CE 蒸馏，配合无标签锚点 KL 正则防止遗忘，随后重置 `Fast-LoRA` 权重至 0。
3. **REM 跨域做梦：** 在已巩固事实中基于词面重叠进行无监督配对，生成 `Step 1 (A→Bridge) → Step 2 (Bridge→B) → Question → Conclusion` 四行推理链；第一层过滤要求共享桥接词数 $\ge 2$ 且 $S_1 \cap S_2 \cap \text{shared} \neq \varnothing$ 并检查生造词，第二层进行两次独立反向忠实度校验（`≥ 4.0/5`），通过样本存入持久化梦境回放池训练 `Slow-LoRA`。
4. **睡醒元更新：** 基于纯内部遥测（`under_consolidation`、`anchor_drift`、`dream_accept_rate`、`incomplete_cot_rate`）按带 PD 阻尼的规则更新 $\phi = (\theta_{\text{fatigue}}, \lambda_{\text{KL}}, N_{\text{nrem}}, T_{\text{dream}})$。

<p align="center">
  <img src="assets/v3_dream_filter_comparison.png" alt="v0.2 至 v0.3 梦境过滤统计对比" width="84%" />
</p>

---

## 快速开始

### 1. 本地离线查看监视器（仅需 CPU）

仓库 `results/` 目录已附带 v0.1–v0.3 的轻量级 JSON 指标、参数演化轨迹与梦境日志，无需 GPU 或模型权重即可本地预览：

```bash
git clone https://github.com/szxtj/HomeoSleep-Brain.git
cd HomeoSleep-Brain
pip install fastapi uvicorn pydantic
uvicorn dashboard.app:app --host 127.0.0.1 --port 8090
```

在浏览器打开 `http://127.0.0.1:8090`。

### 2. 运行单元测试

包含 6 项验证（40 锚点与 50 Retention MCQ 零重叠校验、130 步突发流校验、1,225 对桥接过滤矩阵审计、6 周期元内稳态闭环模拟、离线监视器健康检查及路径/隐私扫描）：

```bash
pip install pytest httpx
PYTHONPATH=. pytest -v
```

### 3. 在免费 Google Colab T4 上复现

在 Colab 中打开 [`notebooks/HomeoSleep_Colab_T4.ipynb`](notebooks/HomeoSleep_Colab_T4.ipynb)（选择 `Runtime -> Change runtime type -> T4 GPU`）。脚本使用 4-bit NF4 + `torch.float16` + `GradScaler(init_scale=32.0)`（不使用 `bf16`），峰值显存约 3.2 GB，支持 `--resume` 断点续跑。

本地重新汇总 3-Seed 统计与误差棒图：

```bash
PYTHONPATH=. python3 src/aggregate_multi_seed.py --seeds 42 137 2026
```

---

## 局限性与后续计划（v0.4）

- **REM 阶段仍依赖已巩固事实文本：** 尽管最终评测严格遵守零上下文约束，当前 REM 做梦阶段仍需从已巩固文本池中采样并在 `mode="base"` 下生成与校验推理链。v0.4 计划探索直接从 `Slow-LoRA` 权重进行无文本回忆与重组。
- **长尾词面碰撞：** 桥接连续性检查已拦截 v0.2 中由泛化词 `ambient` 引发的误判（`A05×B01`）并过滤掉 1,189/1,190（99.92%）的非桥接对，但全矩阵中仍残留 1 例词面碰撞（`A31×B18` 同含 `pulse` 和 `spirals`，修饰词不同），后续需升级为短语或物理量纲级匹配。
- **合成基准范围：** 当前评测基于零预训练污染的合成双域世界（`Vaelor-9` × `Thalassor`），尚未在真实时序语料上验证；后续计划引入真实动态文本流与主动好奇心查询机制。

---

## 相关工作

本工作衔接互补学习系统（CLS）、线性循环状态架构与大语言模型离线巩固方向，同期代表研究包括 *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*（Behrouz et al., [arXiv:2606.03979](https://arxiv.org/abs/2606.03979)）和 *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference*（Lee et al., [arXiv:2605.26099](https://arxiv.org/abs/2605.26099)）。

本仓库的差异化实现集中在四个方面：（1）不依赖外部任务奖励与测试集，基于内部遥测自主更新四项睡眠/可塑性参数；（2）在 `Qwen3.5` 混合架构上完成 Gated DeltaNet 与 MLP 快权重的 3-Seed 层位消融；（3）零重叠四选一 MCQ Log-Likelihood 保留率评测、130 步突发流等预算基准与桥接连续性过滤的两步 CoT 做梦；（4）可在免费 15 GB Colab T4 上单卡复现（峰值显存约 3.2 GB）。

---

## 引用

```bibtex
@misc{homeosleepbrain2026,
  title  = {HomeoSleep-Brain: Parametric Continual Learning via Homeostatic Autonomous Sleep, 2-Step CoT Dreaming, and Meta-Homeostatic Adaptation},
  author = {Justin (szxtj)},
  year   = {2026},
  url    = {https://github.com/szxtj/HomeoSleep-Brain}
}
```

## 开源协议

本仓库中的代码与合成数据集基于 [MIT License](LICENSE) 开源。基础模型权重（`Qwen/Qwen3.5-*`）不在本仓库内分发，遵循其上游原始许可协议。

# 🧠 HomeoSleep-Brain

**零 RAG 纯权重持续学习：内稳态自主睡眠 · 两步思维链跨域做梦 · 元内稳态自我演化（Meta-Homeostatic RSI）**

<p align="center">
  <a href="./README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <img src="assets/multi_seed_errorbars.png" alt="HomeoSleep-Brain 3-Seed 统计验证汇总图" width="96%" />
</p>

> **一句话定位：** HomeoSleep-Brain 让 4-bit 量化大模型（`Qwen/Qwen3.5-2B`，免费 Google Colab T4 上峰值显存仅 **~3.2 GB**）在**完全不借助 RAG 和上下文拼接**的前提下，把流式新知识**纯内化到神经网络权重中**；能根据认知疲劳度自主决定何时入睡、在 REM 睡眠期通过两步因果思维链（2-Step CoT）合成跨域新推理、甚至在**零测试集窥视**下仅凭内部内感受信号**自主改写自己的睡眠与可塑性超参数**。

---

## ✨ 核心实证发现（3-Seed `mean ± std` 统计验证）

所有评测严格执行 **Zero-Context QA** 铁律（严禁 RAG 与历史拼接），通用能力保留率采用 **50 题 A/B/C/D 四选一前向 Log-Likelihood 评测**（经单元测试验证与 40 条 NREM 锚点样本 **0 重叠**，彻底杜绝生成式格式红利）。

### 1. v0.3 元内稳态 RSI：从糟糕初始生理参数中自主“自救”（3 颗独立种子：`42, 137, 2026`）

对照组与实验组均采用 **生物功能分区架构**（`Qwen/Qwen3.5-2B` 4-bit NF4：`Fast-LoRA = deltanet_only` 90 层 `5.91M` 参数；`Slow-LoRA = all_backbone` 186 层 `16.82M` 参数），从完全相同的**故意劣化初始参数** $\phi_{\text{bad}} = (\theta_{\text{fatigue}}=0.85,\; \lambda_{\text{KL}}=0.05,\; N_{\text{nrem}}=4,\; T_{\text{dream}}=1.05)$ 起跑，在 130 步突发流（`max_sleep_cycles = 6`）下公平对照：

| 实验组（`Qwen/Qwen3.5-2B` 4-bit，`n=3` 种子） | Direct Recall (70题) | Cross-Domain 跨域推理 (35题) | Retention MCQ Logit (50题) | 做梦断链率 (`inc`) | 终态生理参数 $\phi_T = (\theta,\; \lambda_{\text{KL}},\; N_{\text{nrem}},\; T_{\text{dream}})$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Control Static Bad**（静态锁定 $\phi_{\text{bad}}$） | `60.00 ± 8.92%` | `27.62 ± 4.36%` | `81.33 ± 3.06%` | `8.80 ± 4.88%` | `(0.85, 0.05, 4.0, 1.05)` *(锁定不变)* |
| **Ours v0.3 Meta-HomeoSleep** *(0 偷看测试集)* | **`69.52 ± 3.60%`** | **`38.10 ± 3.30%`** | **`81.33 ± 6.11%`** | **`4.63 ± 4.24%`** | **`(0.74±0.03, 0.08±0.06, 7.33±1.15, 0.51±0.14)`** |
| **Meta-Homeostasis RSI 净增益** | **`+9.52 pp`** *(3/3 种子全胜，方差降 2.5×)* | **`+10.48 pp`** *(相对 +37.9%，3/3 全胜)* | **`0.00 pp`** *(零额外遗忘代价)* | **`-4.17 pp`** *(较 v0.2 暴降 11.5×)* | 4 项生理参数全部自主演化 |

<p align="center">
  <img src="assets/meta_phi_evolution.png" alt="生理参数自主演化轨迹" width="90%" />
</p>

- **零测试集泄漏闭环：** 每次睡醒后，控制器仅计算三个纯内部内感受信号——`under_consolidation`（刚巩固完的短期缓冲池残余 Loss）、`anchor_drift`（无标签通用锚点上的 KL 漂移）与 `dream_accept_rate / incomplete_cot_rate`（本轮梦境质量），通过带 PD 阻尼的安全更新律无震荡收敛至健康稳态。
- **跨种子峰值表现：** 在 `seed=42` 与 `seed=2026` 两颗独立种子上，`Ours v0.3 Meta-HomeoSleep` 的跨域推理准确率均冲上 **`40.00%`**（`14/35`，反超 v0.2 手工调优且睡满 5 次的 `34.29%`），同时 Retention MCQ 稳守 `80–88%`。

---

### 2. Qwen3.5 原生混合架构消融：Gated DeltaNet 是更优的“数字海马体”（3 颗独立种子：`42, 137, 2026`）

Qwen3.5 原生交替堆叠了 **Gated DeltaNet（`linear_attn`）** 状态空间层与标准 **MLP** 层。我们在相同 `Slow-LoRA`（`all_backbone`）与等睡眠预算（`5` 次）下，将快权重 `Fast-LoRA` 分别单独挂载到两类层上（`Qwen/Qwen3.5-0.8B` fp16）：

| Fast-LoRA 挂载层位（`Qwen/Qwen3.5-0.8B` fp16，`n=3`） | 快权重层数 / 参数量 | Wake 惊奇度降幅 | Direct Recall (70题) | Retention MCQ (50题) | 动力学与稳定性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DeltaNet-only (`linear_attn`)** | **90 层 / `4.43M`** *(少 16.5%)* | `96.05 ± 0.17%` | **`68.57 ± 4.29%`** | **`63.33 ± 12.22%`** | `FastNorm (~0.65)` 紧致，**Direct 方差减半** |
| **MLP-only (`mlp`)** | 72 层 / `5.31M` | `99.14 ± 0.14%` | `64.28 ± 7.96%` | `62.00 ± 5.29%` | `FastNorm (~0.98)` 膨胀，`seed=42` 崩塌至 `55.7%` |

<p align="center">
  <img src="assets/deltanet_vs_mlp_ablation.png" alt="Qwen3.5 DeltaNet vs MLP 层位消融对比" width="90%" />
</p>

> **架构洞察：** 在**快权重参数量减少 16.5%** 的情况下，将短期海马体挂载到 Qwen3.5 的线性门控状态层（**Gated DeltaNet**）在 3-Seed Direct Recall 均值（`+4.29 pp`）与 Retention MCQ 均值（`+1.33 pp`）上双双领先 MLP，且 Direct Recall 跨种子标准差压缩近一半（`±4.29%` vs `±7.96%`）。

---

### 3. 非均匀突发数据流 + 等预算公平对比（`Qwen/Qwen3.5-2B` 4-bit，`max_sleep_cycles = 5`）

在贴近现实的 **130 步非均匀突发流**（`突发段 1: 1–30` 高密度新事实 → `平静熟悉段: 31–90` 60 步重复已知内容 → `突发段 2: 91–130` 第二波冲击）下，机械定时睡眠在平静期白白空转浪费了 **40%（`2/5` 次，`348.75s`）** 预算，而 HomeoSleep 在 60 步平静期**全程保持清醒（`0/5` 浪费）**，将全部 5 次睡眠精准投放到高惊奇度突发段：

| 实验组（等睡眠预算 `max_sleep_cycles = 5`，`seed=42`） | Direct Recall (70题) | Cross-Domain (35题) | Retention MCQ Logit (50题) | 平静期浪费睡眠 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline A**（冻结底座 `Qwen3.5-2B`） | `0.00%` | `0.00%` | `82.0%` *(基线天花板)* | — |
| **Baseline B**（Naive 在线持续微调） | `25.71%` | `8.57%` | `30.0%` *(-52.0 pp 灾难性遗忘)* | — |
| **Baseline C**（固定步数 Wake+NREM） | `80.00%` | `25.71%` | `70.0%` | **`2 / 5` 次浪费** |
| **Ours Full**（HomeoSleep + 2-Step CoT REM） | **`82.86%`** | **`34.29%`** *(+8.58 pp)* | **`70.0%`** *(较 B 挽回 +40 pp)* | **`0 / 5` 次浪费** |

<p align="center">
  <img src="assets/bursty_stream_sleep_allocation.png" alt="突发流等预算睡眠分配时序图" width="92%" />
</p>

---

## 🧬 系统架构与生物神经科学隐喻

HomeoSleep-Brain 将生物大脑的互补学习系统（CLS）与内稳态睡眠理论直接映射到了 Qwen3.5 混合架构上：

1. **清醒期 Wake — 数字海马体（`Fast-LoRA` 挂载于 90 层 Gated DeltaNet）**：
   - 计算当前输入事实的惊奇度 $S_t = \text{CE}(x_t)$，仅当惊奇度超过阈值时才触发快权重瞬时吸收，熟悉内容几乎零算力跳过；
   - 实时计算认知疲劳度 $F_t = \alpha \cdot \text{norm\_sat}(\text{FastLoRA}) + \beta \cdot \text{EMA}(S_t) + \gamma \cdot \text{grad\_conflict}$，超过阈值 $\theta_{\text{fatigue}}$ 即自主入睡。
2. **NREM 深度睡眠 — 单底座零拷贝蒸馏（数字新皮层 `Slow-LoRA`）**：
   - 显存中只加载单份 4-bit 底座，通过切换 `slow+fast`（无梯度 Teacher）与 `slow_only`（Student）完成 KL+CE 巩固蒸馏，并叠加通用锚点 KL 正则防遗忘；
   - 巩固完毕后执行**突触稳态归零（Synaptic Downscaling）**：将 `Fast-LoRA` 清零至 `0.0000`。
3. **REM 跨域做梦 — 两步思维链 + 双层防坍缩过滤**：
   - 纯无监督词面相似度配对（严禁编号对齐与测试集偷看），先显式生成 4 行因果链：`Step 1 (A→Bridge) → Step 2 (Bridge→B) → Question → Conclusion`；
   - **第一层过滤（Bridge Continuity Check + 反拼接审计）**：屏蔽 `ambient/surface` 等泛化词，强制要求原事实共享桥接词数 $\ge 2$ 且 $S_1 \cap S_2 \cap \text{shared\_bridge} \neq \varnothing$，彻底拦截 `tariff coma` 类生硬拼接词与 `A05×B01` 类断桥幻觉；
   - **第二层过滤（双次独立反向忠实度校验）**：仅保留两次独立审查均达标（`≥ 4.0/5`）的高质量梦境并存入持久化梦境回放池。
4. **睡醒元更新 — Meta-Homeostasis RSI 控制器**：
   - 完全不接触任何测试集，仅用内部欠巩固残余 `under_consolidation`、锚点漂移 `anchor_drift` 与梦境质量动态演化 $\phi = (\theta_{\text{fatigue}}, \lambda_{\text{KL}}, N_{\text{nrem}}, T_{\text{dream}})$。

<p align="center">
  <img src="assets/v3_dream_filter_comparison.png" alt="v0.2 至 v0.3 梦境质量跃升对比" width="84%" />
</p>

---

## 🚀 三步快速上手（Quick Start）

### 1. 本地 30 秒启动监视器离线预览（无需 GPU）

仓库已保留全部轻量级 JSON 实验日志（`v0.1`、`v0.2`、`v0.3` 及 3-Seed 汇总数据），无需显卡与大模型权重即可本地打开完整的交互式 **AI Sleep & Meta-Homeostasis Monitor**：

```bash
git clone https://github.com/szxtj/HomeoSleep-Brain.git
cd HomeoSleep-Brain
pip install fastapi uvicorn pydantic
uvicorn dashboard.app:app --host 127.0.0.1 --port 8090
```
浏览器打开 **http://127.0.0.1:8090** 即可自由切换查看 v0.1–v0.3 疲劳曲线、$\phi_t$ 自主演化轨迹与 2-Step CoT 梦境回放。

### 2. 运行 `pytest` 验证数据零泄漏与桥接过滤

自动校验 40 锚点 vs 50 Retention MCQ 零重叠、130 步突发流结构、全量 `1,225` 对跨域桥接过滤矩阵（`35/35` 真对全过、`99.92%` 负样本拦截、`A05×B01` 100% 拦死）、6 周期元内稳态闭环收敛及离线仪表盘可用性：

```bash
pip install pytest httpx
PYTHONPATH=. pytest -v
```

### 3. 在免费 Google Colab T4 上一键复现完整实验

直接打开 [`notebooks/HomeoSleep_Colab_T4.ipynb`](notebooks/HomeoSleep_Colab_T4.ipynb)（选择 `Runtime -> Change runtime type -> T4 GPU`）顺序运行即可。全部实验严格采用 `4-bit NF4 + torch.float16 + GradScaler(init_scale=32.0)`（严禁 `bf16`），峰值显存稳定在 **`~3.2 GB / 14.56 GB`**，并支持 `--resume` 断点续跑。

本地一键汇总多-Seed 统计与误差棒图：

```bash
PYTHONPATH=. python3 src/aggregate_multi_seed.py --seeds 42 137 2026
```

---

## 🔍 诚实的局限性与 v0.4 路线图

开源科研需要同样坦诚地呈现系统边界：

1. **REM 阶段仍借助外部事实文本与冻结底座生成：** 尽管终评严格遵守 100% Zero-Context 纯权重问答，但当前 REM 做梦期仍需读取已巩固的事实文本并切回 `mode="base"` 生成与校验因果链，尚未实现“完全不保存原始文本、直接从权重中做梦”。
2. **极少数词面修饰词碰撞：** 严格 Bridge Continuity Check 已 100% 根除 `A05×B01`（`ambient`）假阳性并拦死 `99.92%`（`1,189/1,190`）负样本，但全矩阵中仍存在 1 例长尾双词碰撞（`A31×B18` 因同含 `pulse` 与 `spirals` 而通过词面检查，实为不同物理修饰词下的两种脉冲）。
3. **合成双域基准环境：** 当前基准构造在零预训练污染的合成世界（`Vaelor-9` 行星物理现象 × `Thalassor` 生态/社会规则）上，尚未在真实动态开放域语料（如实时科研论文/新闻流）中大规模验证。

### 🗺️ v0.4 升级预告
- **True Parametric Dreaming（纯权重无文本做梦）：** 取消文本级已学事实池，直接从 `Slow-LoRA` 权重或潜空间原型中自主回忆并重组梦境；
- **Active Foraging（主动好奇心探索）：** 让模型在清醒期主动发问、定向填补高不确定性的跨域因果缺口；
- **复合名词短语/物理量纲级桥接校验与多跳图谱巩固：** 彻底消除词面修饰词碰撞并拓展至 3 跳以上跨域推理。

---

## 📚 相关工作与差异化定位（Related Work & Positioning）

HomeoSleep-Brain 立足于互补学习系统（CLS）、线性循环状态架构与大语言模型离线记忆巩固的前沿脉络，相关代表工作包括 Google Research 提出的 *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories*（Behrouz et al., [arXiv:2606.03979](https://arxiv.org/abs/2606.03979)）与 *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference*（Lee et al., [arXiv:2605.26099](https://arxiv.org/abs/2605.26099)）等。

与依赖集群算力或重头修改预训练底座的宏观方案不同，**HomeoSleep-Brain** 聚焦以下 4 项独立可复现的开源技术贡献：

1. **零测试集泄漏的内感受元内稳态（Meta-Homeostatic RSI）：** 区别于固定排程或依赖外部奖励信号的离线微调，设计了纯靠内部信号（欠巩固残余、锚点漂移、梦境质量）驱动的 PD 阻尼控制器，在 3-Seed 恶劣初值压力测试下实证了四维生理参数 $\phi = (\theta_{\text{fatigue}}, \lambda_{\text{KL}}, N_{\text{nrem}}, T_{\text{dream}})$ 的自主演化与稳定自救。
2. **Qwen3.5 原生混合架构生物功能分区（`Gated DeltaNet` vs. `MLP`）：** 通过 3 颗独立种子实证了将短期快权重 `Fast-LoRA` 专门隔离在 Qwen3.5 原生 90 层 `linear_attn`（Gated DeltaNet）上，比挂载在 MLP 上减少 `16.5%` 参数量，同时将 Direct Recall 跨种子方差压缩近一半。
3. **严格无偏评测与防坍缩两步做梦机制：** 用 0 重叠 4-Choice MCQ 前向 Log-Likelihood 评测彻底消除生成式格式红利；构建 130 步突发流等预算基准；并通过严格桥接连续性检查（`len(shared) >= 2` 且 $S_1 \cap S_2 \cap \text{shared} \neq \varnothing$）与双次独立反向忠实度校验，将 CoT 断链率压低 11.5 倍。
4. **消费级免费算力闭环与工程门禁：** 通过单份 4-bit 底座零拷贝 KL 蒸馏，将完整训练与评测峰值显存压至 **`~3.2 GB`**（免费 Google Colab T4 一键可跑），并附带 `pytest` 自动化门禁测试与无 GPU 离线监视器。

---

## 📖 引用（Citation）

如果本项目对你的研究或工程有所启发，欢迎引用：

```bibtex
@misc{homeosleepbrain2026,
  title  = {HomeoSleep-Brain: Zero-RAG Parametric Continual Learning via Homeostatic Autonomous Sleep, 2-Step CoT Dreaming, and Meta-Homeostatic Self-Calibration},
  author = {Justin (szxtj)},
  year   = {2026},
  url    = {https://github.com/szxtj/HomeoSleep-Brain}
}
```

---

## 📜 开源协议

本项目基于 [MIT License](LICENSE) 开源。

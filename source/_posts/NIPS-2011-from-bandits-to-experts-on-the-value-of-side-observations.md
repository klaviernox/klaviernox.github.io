---
title: "From Bandits to Experts: On the Value of Side-Observations"
date: 2026-01-02
tags: [bandits]
categories: [Literature Review]
math: true
---

Shie Mannor & Ohad Shamir (NIPS 2011) 提出了图反馈对抗老虎机（Bandits with Side-Observations / Feedback Graphs）的形式化框架，用反馈图序列 $G_1,\dots,G_T$ 统一刻画了从多臂老虎机到专家问题的连续谱，并给出基于独立数 $\alpha(G_t)$ 与团划分数 $\bar\chi(G_t)$ 的算法、上界与信息论下界。

<!--more-->

# 问题模型与核心结论总览

## 形式化设定

考虑有限时域 $T$（提前已知）、动作集 $[k]=\{1,\dots,k\}$ 的对抗式在线学习问题（oblivious adversary）：

- 每轮 $t \in [T]$，动作 $i$ 对应未知但预先固定的奖励 $g_i(t) \in [0,1]$；
- 学习者选择动作 $i_t \in [k]$，获得奖励 $g_{i_t}(t)$，目标是最小化相对事后最优单一动作的期望遗憾：
  $$
  \max_{j\in[k]} \sum_{t=1}^T g_j(t) - \mathbb{E}\!\left[\sum_{t=1}^T g_{i_t}(t)\right]
  $$
- **侧观测（Side-Observations）模型**：选动作 $i$ 后，除获得 $g_i(t)$ 外，对某个动作子集内的每个 $j$，均可构造满足**无偏且有界**条件的随机估计 $\hat g_j(t)$：
  $$
  \mathbb{E}[\hat g_j(t) \mid i_t = i] = g_j(t), \qquad \Pr\big(\lvert \hat g_j(t) \rvert \le b\big) = 1
  $$
  其中常数 $b \ge 1$ 控制估计量的有界程度（放宽 $b$ 允许纳入更多弱相关邻居从而使反馈图更稠密，但 regret 界与 $b$ 成线性正比）。
- **反馈图 $G_t$**：每轮的观测结构编码为顶点集 $[k]$ 上的有向图 $G_t$，有向边 $i \to j$ 表示选 $i$ 能获得对 $j$ 的有效估计 $\hat g_j(t)$。默认每个节点都有自环（选自己总能观测自己），且假设整个图序列 $G_1,\dots,G_T$ 提前已知。
  - **记号约定**：为避免原论文在有向图下的记号混淆（见文末批注），下文统一用 $N_i^{\mathrm{out}}(t) = \{j : i\to j\}$ 表示选 $i$ 能观测到的动作集合，用 $N_j^{\mathrm{in}}(t) = \{i : i\to j\}$ 表示能够观测到 $j$ 的动作集合。当 $G_t$ 为**无向图**（对称观测）时，$N_j^{\mathrm{in}}(t) = N_j^{\mathrm{out}}(t) =: N_j(t)$。
  - **两个极端特例**：$G_t$ 为空图（仅自环）即标准对抗 Bandit；$G_t$ 为完全图即 Full-information Experts。

## 两个核心图论指标

对于任意图 $G$，其反馈难度由两个组合量控制：

1. **独立数（Independence Number）$\alpha(G)$**：最大独立集的大小（图中两两之间均无边的最大点集规模；对有向图指底层无向图的独立数）。
2. **团划分数（Clique-Partition Number）$\bar\chi(G)$**：将顶点集划分为若干团（clique，团内任意两点双向连通）所需的最少团数，等价于补图的色数 $\chi(\bar G)$。

恒有 $1 \le \alpha(G) \le \bar\chi(G) \le k$，且二者之间在一般图上可以存在极大差距。

## 核心理论结果汇总

| 算法 / 下界 | 适用图类型 | Regret 界 | 关键特点与局限 |
| :--- | :--- | :--- | :--- |
| **ExpBan**（Thm. 1） | 固定图 $G_t = G$（无向/有向） | $4b\sqrt{c\log(k)T}$（最优 $c = \bar\chi(G)$） | 找 $c = O(k^{1-\epsilon})$ 团划分是 NP-hard；不支持时变图 |
| **ELP**（Thm. 2） | 时变**无向图** $G_t$ | $O\!\left(b\sqrt{\log(k)\sum_{t=1}^T \alpha(G_t)}\right)$ | 多项式时间可计算；固定无向图下与下界仅差 $\sqrt{\log k}$ |
| **ELP**（Thm. 3） | 时变**有向图** $G_t$ | $O\!\left(b\sqrt{\log(k)\sum_{t=1}^T \bar\chi(G_t)}\right)$ | 无需显式团划分，但依赖 $\bar\chi$ 弱于 $\alpha$ |
| **Lower Bound**（Thm. 4） | 固定图 $G_t = G$（图外无侧观测） | $\Omega\!\left(\sqrt{\alpha(G)T}\right)$（$T \ge 374\alpha(G)^3$） | 信息论下界，与计算复杂度无关 |

---

# 算法一：ExpBan

ExpBan 仅适用于**固定图 $G_t = G$**，思路是将已有算法两层套娃：

1. 将图 $G$ 划分为尽量少的 $c$ 个团 $C_1,\dots,C_c$（同一团内选任意动作都能估计团内所有动作回报）；
2. 对每个团 $C_r$，在其内部运行一个标准 Experts 算法（如 Exponentially Weighted Forecaster），并将整个子算法视为一个“元动作（meta-action）”；
3. 在这 $c$ 个元动作之上运行标准 Bandit 算法（EXP3）。

**Theorem 1**：若 $G_t = G$ 固定，则 ExpBan 的期望遗憾满足
$$
\sum_{t=1}^T g_j(t) - \mathbb{E}\!\left[\sum_{t=1}^T g_{i_t}(t)\right] \le 4b\sqrt{c\log(k)T}
$$
取最优团划分时 $c = \bar\chi(G)$。

**两个本质局限**：
1. **计算不可行性**：由于 $\bar\chi(G) = \chi(\bar G)$，由补图着色的不可近似性结论（Zuckerman, 2007），对一般图在多项式时间内找到满足 $c \le O(k^{1-\epsilon})$（任意 $\epsilon > 0$）的团划分是 NP-hard。因此受计算约束时，ExpBan 在最坏情况下无法显著优于标准 Bandit 的 $\tilde O(\sqrt{kT})$；
2. **无法适应时变图** $G_t$。

---

# 算法二：ELP（Exponentially-Weighted with Linear Programming）

ELP 保留了 EXP3 的指数加权框架，但将**均匀探索**替换为**由线性规划求出的图自适应探索分布**，并利用侧观测构造低方差的重要性加权估计。

## 算法流程（Algorithm 2）

输入参数 $\beta \in (0, \frac{1}{2bk})$、各轮反馈图 $G_t$。初始化 $w_j(1) := 1/k$（$\forall j\in[k]$）。对 $t = 1,\dots,T$：

1. **求解探索分布（LP）与探索率**：
   $$
   \{s_i(t)\}_{i\in[k]} = \arg\max_{\substack{s_i \ge 0 \\ \sum_i s_i = 1}} \min_{j\in[k]} \sum_{l \in N_j^{\mathrm{in}}(t)} s_l, \qquad m_t := \min_{j\in[k]} \sum_{l \in N_j^{\mathrm{in}}(t)} s_l(t), \qquad \gamma(t) := \frac{\beta b}{m_t}
   $$
2. **混合采样**：令 $q_i(t) := \dfrac{w_i(t)}{\sum_{l=1}^k w_l(t)}$，按分布
   $$
   p_i(t) := \big(1 - \gamma(t)\big) q_i(t) + \gamma(t) s_i(t)
   $$
   采样动作 $i_t$，获得真实回报 $g_{i_t}(t)$ 以及所有 $j \in N_{i_t}^{\mathrm{out}}(t)$ 的无偏估计 $\hat g_j(t)$。
3. **图反馈重要性加权估计**：记动作 $j$ 本轮被观测到的概率为 $P_j(t) := \sum_{l\in N_j^{\mathrm{in}}(t)} p_l(t)$，构造
   $$
   \tilde g_j(t) := \begin{cases}
   \dfrac{\hat g_j(t)}{P_j(t)}, & \text{if } i_t \in N_j^{\mathrm{in}}(t), \\[8pt]
   0, & \text{otherwise.}
   \end{cases}
   $$
4. **指数权重更新**：对所有 $j \in [k]$，
   $$
   w_j(t+1) = w_j(t)\exp\!\big(\beta \tilde g_j(t)\big)
   $$

## 理论保证（Theorem 2 & Theorem 3）

- **Theorem 2（无向图）**：若所有 $G_t$ 均为无向图且 $\beta \in (0, \frac{1}{2bk})$，则对任意固定动作 $j$：
  $$
  \sum_{t=1}^T g_j(t) - \mathbb{E}\!\left[\sum_{t=1}^T g_{i_t}(t)\right] \le 3\beta b^2 \sum_{t=1}^T \alpha(G_t) + \frac{\ln k}{\beta}
  $$
  取最优 $\beta = \sqrt{\dfrac{\ln k}{3b^2 \sum_{t=1}^T \alpha(G_t)}}$，得到 $2b\sqrt{3\ln(k)\sum_{t=1}^T \alpha(G_t)}$（注：原论文 Eq. (3) 漏写了系数 $2$）。

- **Theorem 3（有向图）**：放宽至一般有向图 $G_t$，在相同条件下有：
  $$
  \sum_{t=1}^T g_j(t) - \mathbb{E}\!\left[\sum_{t=1}^T g_{i_t}(t)\right] \le 3\beta b^2 \sum_{t=1}^T \bar\chi(G_t) + \frac{\ln k}{\beta}
  $$
  取最优 $\beta$ 得到 $2b\sqrt{3\ln(k)\sum_{t=1}^T \bar\chi(G_t)}$。

## 绕开 NP-hard 调参的技巧

最优学习率 $\beta$ 依赖 $\sum_{t=1}^T \alpha(G_t)$（或 $\sum_{t=1}^T \bar\chi(G_t)$），但精确计算或近似这两个图论量都是 NP-hard。论文采用经典的**倍增网格 + 元 Bandit** 方案绕过该障碍：

- 由于 $\frac{1}{T}\sum_{t=1}^T \alpha(G_t) \in [1, k]$，维护 $\lceil \log_2 k \rceil$ 个 ELP 副本，第 $i$ 个副本按假设值 $\sum_{t=1}^T \alpha(G_t) = 2^{i-1}T$ 设定 $\beta$（必存在某个副本误差在 $2$ 倍以内）；
- 将这 $\lceil \log_2 k \rceil$ 个副本视为元动作，在外层套一个 EXP3 选择副本，仅多付出 $O(\sqrt{\log^2(k)T})$ 的额外遗憾，从而在**多项式时间**内达到与已知最优 $\beta$ 同阶的 regret（差对数因子）。

---

# ELP 理论分析与无向图核心引理

下面把 ELP 分析中最核心的两块图论引理与 Theorem 2 的主线证明理顺。

## 核心引理 1：无向图加权比率上界

**Lemma（无向图方差控制引理）**：设 $G = (V, E)$ 为带自环（$j \in N_j$）的无向图，对任意严格正权 $p_1,\dots,p_k > 0$，均有
$$
\sum_{j \in V} \frac{p_j}{\sum_{l \in N_j} p_l} \le \alpha(G)
$$

**证明（对顶点数 $|V|$ 归纳）**：
- 当 $|V| = 0$ 或 $|V| = 1$ 时显然成立。
- 设 $|V| \ge 1$，记每个顶点的邻域权重和为 $d_v := \sum_{l \in N_v} p_l > 0$。取邻域权重和最小的顶点：
  $$
  v^* \in \arg\min_{v \in V} d_v
  $$
- **对 $N_{v^*}$ 内的顶点求和**：由 $v^*$ 的极小性，对所有 $u \in N_{v^*}$ 均有 $d_u \ge d_{v^*}$，因此
  $$
  \sum_{u \in N_{v^*}} \frac{p_u}{d_u} \le \sum_{u \in N_{v^*}} \frac{p_u}{d_{v^*}} = \frac{\sum_{u \in N_{v^*}} p_u}{\sum_{l \in N_{v^*}} p_l} = 1
  $$
- **对剩余子图递归**：令 $V' := V \setminus N_{v^*}$，记导出子图 $G' := G[V']$。对任意 $u \in V'$，其在 $G'$ 中的邻域 $N'_u = N_u \cap V' \subseteq N_u$，故 $0 < p_u \le d'_u := \sum_{l \in N'_u} p_l \le d_u$，从而 $\dfrac{p_u}{d_u} \le \dfrac{p_u}{d'_u}$。结合归纳假设：
  $$
  \sum_{u \in V} \frac{p_u}{d_u} = \sum_{u \in N_{v^*}} \frac{p_u}{d_u} + \sum_{u \in V'} \frac{p_u}{d_u} \le 1 + \sum_{u \in V'} \frac{p_u}{d'_u} \le 1 + \alpha(G')
  $$
- **利用无向图的对称性**：因为 $V' = V \setminus N_{v^*}$ 且 $G$ 为无向图，$v^*$ 与 $V'$ 中任何顶点之间都没有边。任取 $G'$ 的一个最大独立集 $I'$，则 $I' \cup \{v^*\}$ 必为 $G$ 的一个独立集，故 $1 + \alpha(G') \le \alpha(G)$。综上得证。$\blacksquare$

> 注意：在 ELP 中，初始 $w_j(1) = 1/k > 0$，每步指数更新保持 $w_j(t) > 0$，且 $\gamma(t) < 1/2$，故 $p_j(t) \ge (1-\gamma(t))q_j(t) > 0$ 恒成立，严格满足引理的正权条件。

## 核心引理 2：LP 最优值 $m_t$ 与图论量的关系

注意到 $1/m_t$ 实际上就是图 $G_t$ 的**分数支配数（fractional domination number）**。虽然直接找极大独立集或最优团划分可能困难，但只要在 LP 可行域 $\Delta_k$ 中构造一个可行解，就能自动给出 $m_t$ 的下界：

- **无向图**：任取 $G_t$ 的一个**极大独立集** $I$（注意极大独立集必是支配集，即每个点 $j \in [k]$ 至少与 $I$ 中一个点相邻或自身在 $I$ 中）。在 $I$ 上放均匀分布 $s_i = 1/|I|$（$i\in I$），则对任意 $j\in[k]$ 有 $\sum_{l\in N_j(t)} s_l \ge 1/|I| \ge 1/\alpha(G_t)$，从而
  $$
  m_t \ge \frac{1}{\alpha(G_t)} \implies \gamma(t) = \frac{\beta b}{m_t} \le \beta b\,\alpha(G_t)
  $$
- **有向图**：取最优团划分 $C_1,\dots,C_{\bar\chi(G_t)}$，每团任选一个代表点赋予权重 $1/\bar\chi(G_t)$，同理可得
  $$
  m_t \ge \frac{1}{\bar\chi(G_t)} \implies \gamma(t) = \frac{\beta b}{m_t} \le \beta b\,\bar\chi(G_t)
  $$

此外，取均匀分布 $s_i \equiv 1/k$ 可知 $m_t \ge 1/k$（因每点有自环），因此只要 $\beta \in (0, \frac{1}{2bk})$，必有
$$
\gamma(t) = \frac{\beta b}{m_t} \le \beta b k < \frac{1}{2}
$$

## Theorem 2 证明主线（势函数法）

1. **估计量性质与步长截断**：条件于历史 $\mathcal{F}_{t-1}$，易验 $\mathbb{E}[\tilde g_j(t) \mid \mathcal{F}_{t-1}] = g_j(t)$，且二阶矩满足
   $$
   \mathbb{E}\big[\tilde g_j(t)^2 \mid \mathcal{F}_{t-1}\big] = \sum_{l \in N_j(t)} p_l(t) \frac{\mathbb{E}[\hat g_j(t)^2 \mid i_t = l]}{P_j(t)^2} \le \frac{b^2}{P_j(t)}
   $$
   更重要的是，LP 探索项保证了每个动作的观测概率下界：
   $$
   P_j(t) = \sum_{l\in N_j(t)} p_l(t) \ge \gamma(t)\sum_{l\in N_j(t)} s_l(t) \ge \gamma(t) m_t = \beta b
   $$
   于是 $\lvert \beta \tilde g_j(t) \rvert \le \dfrac{\beta b}{P_j(t)} \le 1$ 几乎必然成立，从而可以对 $x = \beta \tilde g_j(t)$ 合法使用不等式 $e^x \le 1 + x + x^2$（对所有 $x \le 1$ 成立，包括 $\hat g_j(t) < 0$ 的情况）。

2. **势函数上下界**：记 $W(t) := \sum_{j=1}^k w_j(t)$，则 $W(1) = 1$。
   - 对任意固定动作 $j^*$，有下界：
     $$
     \ln\frac{W(T+1)}{W(1)} \ge \ln w_{j^*}(T+1) = -\ln k + \beta \sum_{t=1}^T \tilde g_{j^*}(t)
     $$
   - 单步上界：利用 $e^x \le 1 + x + x^2$ 及 $\ln(1+z) \le z$，
     $$
     \ln\frac{W(t+1)}{W(t)} = \ln\sum_{j=1}^k q_j(t)\exp\!\big(\beta\tilde g_j(t)\big) \le \beta \sum_{j=1}^k q_j(t)\tilde g_j(t) + \beta^2 \sum_{j=1}^k q_j(t)\tilde g_j(t)^2
     $$

3. **取期望并代入两块引理**：
   - **一阶项（含探索代价）**：由 $p_j(t) \ge (1-\gamma(t))q_j(t)$ 及 $g_j(t)\in[0,1]$，
     $$
     \sum_{j=1}^k q_j(t) g_j(t) \le \sum_{j=1}^k p_j(t) g_j(t) + \gamma(t)\sum_{j=1}^k q_j(t)g_j(t) \le \mathbb{E}[g_{i_t}(t)\mid\mathcal{F}_{t-1}] + \gamma(t)
     $$
     结合引理 2（以及 $b \ge 1 \implies b \le b^2$），$\gamma(t) \le \beta b\,\alpha(G_t) \le \beta b^2\alpha(G_t)$。
   - **二阶项（方差代价）**：因 $\gamma(t) < 1/2$，有 $q_j(t) \le \dfrac{p_j(t)}{1-\gamma(t)} \le 2p_j(t)$。再代入核心引理 1：
     $$
     \beta^2 \sum_{j=1}^k q_j(t)\mathbb{E}[\tilde g_j(t)^2\mid\mathcal{F}_{t-1}] \le 2\beta^2 b^2 \sum_{j=1}^k \frac{p_j(t)}{P_j(t)} \le 2\beta^2 b^2 \alpha(G_t)
     $$

4. **合并**：对 $t=1,\dots,T$ 求和、取全期望并同除以 $\beta$，两项系数 $1 + 2 = 3$ 恰好合出 Theorem 2：
   $$
   \sum_{t=1}^T g_{j^*}(t) - \mathbb{E}\!\left[\sum_{t=1}^T g_{i_t}(t)\right] \le 3\beta b^2 \sum_{t=1}^T \alpha(G_t) + \frac{\ln k}{\beta}
   $$

> 这套推导也清楚解释了 **LP 在 ELP 中的双重作用**：（1）强制 $P_j(t) \ge \beta b$ 使得指数展开成立；（2）使探索代价 $\gamma(t) = \beta b/m_t$ 自动被 $\alpha(G_t)$（或 $\bar\chi(G_t)$）控制，全程无需显式求解 NP-hard 图问题。

## 有向图为何退化为 $\bar\chi(G_t)$

- **为什么无向图证明失效**：在有向图中，$v^*$ 移去 $N_{v^*}^{\mathrm{in}}$ 后，$v^*$ 仍可能有指向 $V'$ 的出边，因此 $I' \cup \{v^*\}$ 不再构成独立集；若改移去 $N_{v^*}^{\mathrm{out}}$，则分子和 $\sum_{u\in N_{v^*}^{\mathrm{out}}} p_u$ 与分母 $d_{v^*} = \sum_{l\in N_{v^*}^{\mathrm{in}}} p_l$ 不匹配。
- **如何得到 $\bar\chi(G_t)$（Theorem 3）**：将 $G_t$ 划分为 $\bar\chi(G_t)$ 个团 $C_1,\dots,C_{\bar\chi(G_t)}$。对任意 $j \in C_r$，团内所有点都在 $N_j^{\mathrm{in}}(t)$ 中，故 $P_j(t) \ge \sum_{l\in C_r} p_l(t)$，逐团求和立得
  $$
  \sum_{j=1}^k \frac{p_j(t)}{P_j(t)} = \sum_{r=1}^{\bar\chi(G_t)} \sum_{j\in C_r} \frac{p_j(t)}{P_j(t)} \le \sum_{r=1}^{\bar\chi(G_t)} \frac{\sum_{j\in C_r} p_j(t)}{\sum_{l\in C_r} p_l(t)} = \bar\chi(G_t)
  $$
- **反例直觉（原论文 Footnote 3）**：若不利用概率分布 $p$ 本身的下界（$\gamma$-混合），仅在全单纯形 $\Delta_k$ 上取上确界，则即使 $\alpha(G)=1$，比率和也能逼近 $k$。典型例子是**传递竞赛图（transitive tournament）**：当 $i \le j$ 时连边 $i \to j$，任意两点间都有边故 $\alpha(G)=1$，而 $N_j^{\mathrm{in}} = \{1,\dots,j\}$；若取急剧递增的权重 $p_j \propto M^j$（$M \to \infty$），则每一项 $\frac{p_j}{\sum_{l=1}^j p_l} \to 1$，总和逼近 $k$。这也是原作者当时猜想 $\alpha(G)$ 不是有向图正确刻画的原因（后来被 Alon et al. 通过利用探索下界解决，见文末）。

---

# 信息论下界与典型图例

## 下界（Theorem 4）

**Theorem 4**：设反馈图固定为 $G_t = G$，且图中未连边的动作间不存在任何侧观测。则存在随机化对手，使得对任意 $T \ge 374\alpha(G)^3$ 及任意学习算法，期望遗憾满足
$$
\text{Regret}_T \ge 0.06\sqrt{\alpha(G)T}
$$
（若所有节点最大度不超过 $d$，时间门槛可放宽至 $T \ge \Omega(d^2\alpha(G))$。）

- **证明直觉**：取 $G$ 的一个最大独立集 $I$（$|I|=\alpha(G)$）。因为 $I$ 中任意两点无边，对手可以把非 $I$ 中的所有动作设为无用/低回报动作，在 $I$ 上嵌入标准的 $\alpha(G)$-臂对抗老虎机难例，直接归约到经典 $\Omega(\sqrt{nT})$ 下界。
- **紧性**：在固定无向图下，下界 $\Omega(\sqrt{\alpha(G)T})$ 与 ELP 上界 $O(\sqrt{\alpha(G)\log(k)T})$ 仅差 $\sqrt{\log k}$ 因子。

## 三个典型图例（$\alpha(G)$ vs $\bar\chi(G)$ 的本质差异）

Section 6 的三个例子非常直观地展示了图结构如何决定 regret 以及 ELP 相对 ExpBan 的优势：

1. **“超级动作（Super-action）”星型图**：存在一个动作能观测所有其他动作的回报，而其余 $k-1$ 个动作各自只能观测自己。尽管该动作像“全知视角”，但 $\alpha(G) = k-1$——由下界可知，对最坏情况 regret **几乎没有帮助**（拉超级动作本身有 regret 代价，拉多了亏回报，拉少了信息不足）。
2. **度量空间中的球填充 vs 球覆盖**：动作位于度量空间中，距离 $\le r$ 则连边。此时 $\alpha(G)$ 对应半径 $r$ 的**球填充数（packing number）**，$\bar\chi(G)$ 对应**球覆盖数（covering number）**。
   - 例如动作集为 $\{0, 1/2, 1\}^n$（共 $k=3^n$ 个点），取 $\ell_\infty$ 度量及 $r \in (1/2, 1)$：任意两个半径 $r > 1/2$ 的球无法不重叠地放进 $[0,1]^n$，故球填充数为 $1$；但 $\{0,1\}^n$ 的每个顶点都需要单独的球覆盖，球覆盖数至少为 $2^n = k^{\log_3 2} \approx k^{0.63}$，二者呈多项式级差距。
3. **Erdős–Rényi 随机图 $G(k, p)$**：当 $p \in (0,1)$ 为常数时，高概率有 $\alpha(G) = O(\log k)$，而 $\bar\chi(G) = \Omega(k/\log k)$。这导致 ExpBan 的界退化为 $O(\sqrt{kT})$，而 ELP 可达到 $O(\sqrt{\log^2(k)T})$，几乎追平 Experts。

---

# 精读批注与原论文勘误

读原文时有几处记号混用和小笔误，整理备忘：

1. **有向图下的 $N_j(t)$ 出/入邻居混用**：Sec. 2 先将 $N_j(t)$ 定义为“能对 $j$ 给出估计的动作集合”（即入邻居 $N_j^{\mathrm{in}}(t)$，这也是 Algorithm 2 分母 $\sum_{l\in N_j(t)} p_l(t)$、指示条件 $i_t \in N_j(t)$ 以及 LP 约束的正确含义），但紧接着又写“边 $i\to j \iff j\in N_i(t)$”以及 Algorithm 2 中“Compute $\hat g_j(t)$ for all $j\in N_{i_t}(t)$”（此时其实是出邻居 $N_{i_t}^{\mathrm{out}}(t)$）。无向图下二者一致，有向图推导时必须显式区分。
2. **Algorithm 2 印刷笔误**：循环第一行写作 $p_i(t) := (1-\gamma(t))\frac{w_i(t)}{\sum_{l=1}^k w_l(k)} + \gamma(t)s_i(t)$，分母里的 $w_l(k)$ 应为 $w_l(t)$。
3. **Eq. (3) 与 Eq. (5) 漏掉常数因子 $2$**：将最优 $\beta = \sqrt{\frac{\log k}{3b^2 S}}$ 代入 $3\beta b^2 S + \frac{\log k}{\beta}$，两项相等各为 $b\sqrt{3\log(k)S}$，相加应为 $2b\sqrt{3\log(k)S}$，原论文 Eq. (3) 和 Eq. (5) 少写了前面的 $2$。
4. **倍增网格的表述瑕疵**：Sec. 4.1 写“创建 $\lceil\log k\rceil$ 个 ELP 副本，第 $i$ 个副本假设 $\sum_{t=1}^T \alpha(G_t) = 2^{i-1}$”。由于 $\sum_{t=1}^T \alpha(G_t) \in [T, kT]$，实际应假设**平均独立数**为 $2^{i-1}$（即 $\sum_{t=1}^T \alpha(G_t) = 2^{i-1}T$），才对应 $\lceil\log_2 k\rceil$ 份拷贝。

---

# 遗留问题与后续研究脉络

## 本文留下的开放问题（Sec. 8）

1. **有向图 gap**：有向图上界 $\bar\chi(G)$ 与下界 $\alpha(G)$ 之间的差距能否闭合？
2. **时变图下界**：Theorem 4 依赖固定图归约，如何证明时变图 $G_t$ 下的紧下界？
3. **反馈图未知或事后揭示**：ELP 要求决策前已知 $G_t$（以便解 LP），若只在选完 $i_t$ 后才知道本次观测到了哪些动作（uninformed setting），或图结构仅部分已知，该如何设计算法？
4. **其他推广**：高概率界（high-probability bounds）以及与策略类竞争（类似 EXP4）。

## 后续发展脉络简述

这篇 NIPS 2011 论文直接开启了 **Bandits with Feedback Graphs** 方向，后续几篇关键工作陆续解决了上述开放问题：

- **Alon, Cesa-Bianchi, Gentile & Mansour (NIPS 2013; 期刊版 JMLR 2017)**：*From Bandits to Experts: A Tale of Domination and Independence*。直接闭合了本文留下的有向图 gap 与事后揭示图问题。他们指出：只要利用采样分布中的探索下界 $\gamma$，即使对**有向带自环图**，加权比率和也满足 $\sum_{j=1}^k \frac{p_j}{P_j} = O(\alpha(G)\log(k/\gamma))$（在传递竞赛图反例中，只要 $p_1 \ge \gamma$，积分放缩即得 $\sum_{j=1}^k \frac{p_j}{\sum_{l\le j} p_l} \le 1 + \ln(1/\gamma)$，不再爆炸到 $k$）。由此提出 **Exp3-SET**（无需解 LP，支持**事后揭示** $G_t$，在固定/时变有向自环图上均可达到 $\tilde O(\sqrt{\alpha T})$）与 **Exp3-DOM**（利用支配集进一步改进对数因子）。
- **Alon, Cesa-Bianchi, Dekel & Koren (COLT 2015)**：*Online Learning with Feedback Graphs: Beyond Bandits*。去掉了“每个节点必须有自环”的假设（选动作 $i$ 未必能观测 $i$ 自己的回报），建立了一般有向反馈图 minimax regret 的完整**三分法刻画**：
  - **强可观测（Strongly observable）**（每点或有自环，或被所有其他点观测）：$\tilde\Theta(\sqrt{\alpha(G)T})$；
  - **弱可观测（Weakly observable）**（非强可观测，但每点入度 $\ge 1$）：$\tilde\Theta(\delta(G)^{1/3}T^{2/3})$，其中 $\delta(G)$ 为弱支配数（weakly dominating number）；
  - **不可观测（Unobservable）**：$\Theta(T)$。
- **进一步延伸**：随机环境下的图反馈老虎机由 Caron et al. (ICML 2012) 等开启；后续工作进一步研究去除多余对数因子、基于 FTRL / Tsallis-INF 的 Best-of-Both-Worlds 算法，以及随机/未知反馈图下的实例相关界。

---

# 延伸思考：为什么是这些图论参数？

## 1. $\alpha(G)$ 与 $\bar\chi(G)$ 的不同出身：本质复杂度 vs 构造/放缩产物

论文里同时出现 $\alpha(G)$ 和 $\bar\chi(G)$，但它们在理论中的地位完全不同：

- **$\alpha(G)$ 是问题本质的“有效臂数”（并非放缩凑出）**：
  - **下界是构造性的**：独立集中的动作两两无边、互不提供侧观测，对手把高回报藏在最大独立集里，原问题直接退化成标准 $\alpha(G)$-臂对抗老虎机，因此 $\Omega(\sqrt{\alpha(G)T})$ 不可绕过。
  - **上界的不等式本身是紧的**：对无向图，方差和存在严格等式
    $$
    \sup_{p\in\Delta_k} \sum_{j=1}^k \frac{p_j}{\sum_{l\in N_j} p_l} = \alpha(G)
    $$
    （将概率均匀押在最大独立集上即可取到等号）。归纳证明中“每步选 $v^*$ 并删去 $N_{v^*}$”，本质上就是在构造性地抠出一个独立集。至于探索代价里原本出现的是分数支配数 $\gamma_f(G) = 1/m_t \le \alpha(G)$，因为方差项与下界均已卡在 $\alpha(G)$，这一步合并同类项并不损失阶数。
- **$\bar\chi(G)$ 的两处出现性质不同**：
  - 在 **ExpBan** 中，它是**算法构造直接产生的代价**：为了直接复用 Experts + EXP3 黑盒，必须把动作硬划分成组内两两可观测的块（按定义即团），代价是丢弃了所有跨团侧观测边。
  - 在 **有向图 ELP（Thm. 3）** 中，它则是**证明放缩凑出来的权宜之计**：ELP 算法本身并未做团划分，只是因为无向图归纳引理在有向图上失效，作者假想按团划分并暴力缩小分母 $P_j(t)$，既丢掉了跨团有向边，也未利用概率下界 $\gamma$（因此后续 Alon et al. 2013 用上 $\gamma$ 后便重新压回了 $\alpha(G)$）。

| 出现位置 | 参数 | 来源本质 |
| :--- | :--- | :--- |
| 信息论下界（Thm. 4） | $\alpha(G)$ | **构造性**：在最大独立集上嵌入 $\alpha(G)$-臂标准 Bandit |
| 无向图 ELP（Thm. 2） | $\alpha(G)$ | **紧上界**：$\sup_p \sum_j \frac{p_j}{P_j}$ 本身严格等于 $\alpha(G)$ |
| 固定图 ExpBan（Thm. 1） | $\bar\chi(G)$ | **算法构造产物**：为了套 Experts 黑盒，硬划分成团 |
| 有向图 ELP（Thm. 3） | $\bar\chi(G)$ | **较松的证明放缩**：无向图引理失效后的权宜之计（后续已压回 $\alpha(G)$） |

## 2. $\alpha(G)$ 是终点吗？——不同设定下的图参数分化

在**对抗式 + 带自环（强可观测）+ 最坏情况 minimax** 设定下，$\alpha(G)$ 确实已经做到头（信息论下界已卡死，后续只能改进对数因子）。但只要放宽其中任一前提，就会自然出现更精细或不同的图结构参数：

- **去掉自环（弱可观测图）$\to$ 弱支配数 $\delta(G)$**：无法边拿奖励边观测自己时，瓶颈转为“最少拉多少探针动作覆盖全图”，minimax regret 相变为 $\tilde\Theta(\delta(G)^{1/3}T^{2/3})$。
- **转向随机实例相关设定 $\to$ 加权支配覆盖 LP**：当每个次优臂有固定次优间隙 $\Delta_i = \mu^* - \mu_i$ 且追求 $O(\log T)$ 遗憾时，最优臂出邻居 $N_{i^*}^{\mathrm{out}}$ 几乎免费观测，剩余节点的渐近复杂度由以 $\Delta_i$ 为权重的最小支配线性规划决定：
  $$
  \min_{x \ge 0} \sum_{i \ne i^*} x_i \Delta_i \quad \text{s.t.} \quad \sum_{j \in N_i^{\mathrm{in}}} x_j \ge \frac{1}{\mathrm{KL}(\nu_i, \nu^*)},\;\; \forall i \ne i^*
  $$
- **有向图的精细分析 $\to$ 最大无环导出子图 $\mathrm{mas}(G)$**：满足 $\alpha(G) \le \mathrm{mas}(G) \le \bar\chi(G)$（如传递竞赛图 $\alpha=1$ 但 $\mathrm{mas}=k$）；在无探索混合或试图彻底消除多余对数因子的精细分析中，有向图的拓扑序与环结构会使 $\mathrm{mas}(G)$ 成为关键中介量。
- **概率反馈边 $p_{ij}\in[0,1]$ $\to$ 极小极大方差比率**：离散独立数推广回其连续解析原型 $\sup_{q\in\Delta_k}\sum_i \frac{q_i}{\sum_j q_j p_{ji}}$，$\alpha(G)$ 只是其在 $0/1$ 无向邻接矩阵上的组合特例。

> **延伸阅读**：上述图论参数并不是各自孤立凑出来的，而是交互决策理论中**“探索代价（Regret） vs 信息增益（Information Gain）”**统一变分权衡在离散图结构上的解析解或对偶值——例如 minimax 设定下的 **DEC（Decision-Estimation Coefficient）**、**Information Ratio（IDS）**、**Partial Monitoring 单元分解**，以及随机实例相关设定下的 **Graves–Lai 变分下界**。


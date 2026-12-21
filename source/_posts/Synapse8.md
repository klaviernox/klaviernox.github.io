---
title: S8-FTRL
date: 2026-02-07
tags: [bandits]
categories: [Synapse]
math: true
---

在一个 semi-bandit 反馈的时变图上，使用 FTRL 算法求在线最小费用最大流问题（在线最短路），实现亚线性 regret bound 的定理证明

<!--more-->

# Proof

这里我们采用标准的在线凸优化（Online Convex Optimization, OCO）与组合半老虎机（Combinatorial Semi-Bandit）证明框架。

## 1. 符号定义与准备 (Preliminaries)

首先定义问题的数学框架，确保符号统一。考虑一张拓扑固定、**边权（成本）时变**的有向图 $G = (\mathcal{V}, \mathcal{E})$（例如有向无环图 DAG），源点为 $s$，汇点为 $d$（$s \neq d$）。记边集 $\mathcal{E} = \{1, \dots, m\}$，所有从 $s$ 到 $d$ 的简单路径集合为 $\mathcal{P}$。不妨设每条边 $e \in \mathcal{E}$ 至少属于一条有效路径（永远不在任何 $s$-$d$ 路径上的冗余边可预先删去）。

对于任意简单路径 $\rho \in \mathcal{P}$，定义其指示向量 $\chi(\rho) \in \{0, 1\}^m$，全体路径指示向量集合记为 $\mathcal{X} := \{\chi(\rho) : \rho \in \mathcal{P}\} \subset \{0, 1\}^m$，其凸包即为单位流多面体（Flow Polytope）$\Xi := \mathrm{Conv}(\mathcal{X})$。

> **Flow polytope 并不等同于路径上的概率单纯形（Probability simplex over paths）**
>
> - **路径概率单纯形** $\Delta_{\vert \mathcal{P} \vert}$ 是对所有简单路径取一个概率分布 $\pi \in \Delta_{\vert \mathcal{P} \vert}$，满足 $\sum_{\rho \in \mathcal{P}} \pi(\rho) = 1$，维数为路径总数 $\vert \mathcal{P} \vert$（可能关于 $m$ 呈指数级）。
> - **流多面体**
>
>     $$
>     \Xi = \mathrm{Conv}(\mathcal{X}) = \mathrm{Conv}\{\chi(\rho) : \rho \in \mathcal{P}\} \subset [0, 1]^m
>     $$
>
>     则是“边使用向量 / 分数流”的集合，维数仅为边数 $m$。
>
> 给定路径分布 $\pi \in \Delta_{\vert \mathcal{P} \vert}$，定义对应的边流向量：
> $$
> x = \sum_{\rho \in \mathcal{P}} \pi(\rho)\chi(\rho) \in \Xi
> $$
> 反之，对任意分数流 $x \in \Xi$，均存在路径分布 $\pi \in \Delta_{\vert \mathcal{P} \vert}$ 将其实现为边的期望使用量（例如在 DAG 上，利用**流分解定理**可在 $O(m\vert \mathcal{V}\vert)$ 时间内将任意单位流 $x \in \Xi$ 精确分解为至多 $m$ 条简单路径的凸组合）。
>
> 它们不是同一个集合，原因很简单：
>
> - $\Delta_{\vert \mathcal{P} \vert}$ 的变量是“每条路径被选中的概率”；
> - $\Xi = \mathrm{Conv}(\mathcal{X})$ 的变量是“每条边的期望使用概率（边际流）”，将优化空间从指数维压缩到了 $m$ 维。

记路径长度（即 $\Xi$ 中向量的 $\ell_1$ 范数）上下界为：
$$
1 \le \Vert x \Vert_1 \le B := \max_{x \in \Xi} \Vert x \Vert_1 \le m, \quad \forall x \in \Xi
$$
（因 $s \neq d$，每条有效路径至少包含 $1$ 条边，故 $\Vert x \Vert_1 \ge 1$。）

在每一轮 $t = 1, \dots, T$：

1. 环境选定非负有界边成本向量 $\ell_t \in [0, C_{\max}]^m$（第 $e$ 条边成本为 $\ell_{t, e} = C_e(t) \in [0, C_{\max}]$），因此 $\Vert \ell_t \Vert_\infty \le C_{\max}$。
2. 算法根据历史观测 $\mathcal{F}_{t-1}$ 确定本轮的采样分数流 $\tilde{x}_t \in \Xi$，经流分解无偏采样出一条路径 $\rho_t \in \mathcal{P}$（记随机指示向量 $X_t := \chi(\rho_t) \in \mathcal{X}$），满足：

    $$
    \mathbb{E}[X_t \mid \mathcal{F}_{t-1}] = \tilde{x}_t, \qquad q_e(t) := \mathbb{P}(e \in \rho_t \mid \mathcal{F}_{t-1}) = \tilde{x}_{t, e}
    $$

    从而当轮期望成本满足 $\mathbb{E}[\langle \ell_t, X_t \rangle \mid \mathcal{F}_{t-1}] = \langle \ell_t, \tilde{x}_t \rangle$。
3. **Semi-bandit 反馈与估计器**：算法仅观测到所走路径 $\rho_t$ 上各边的真实成本 $\{\ell_{t, e} : e \in \rho_t\}$，并构造重要性加权（Importance-Weighted）损失估计器 $\hat{\ell}_t \in \mathbb{R}^m$：

    $$
    \hat{\ell}_e(t) = \frac{\ell_{t, e}}{q_e(t)} \mathbf{1}\{e \in \rho_t\}, \quad e = 1, \dots, m
    $$

    只要 $q_e(t) > 0$，该估计器基于全部历史 $\mathcal{F}_{t-1}$ 满足条件无偏性：

    $$
    \mathbb{E}[\hat{\ell}_e(t) \mid \mathcal{F}_{t-1}] = \frac{\ell_{t, e}}{q_e(t)} \cdot \mathbb{P}(e \in \rho_t \mid \mathcal{F}_{t-1}) = \ell_{t, e} \implies \mathbb{E}[\hat{\ell}_t \mid \mathcal{F}_{t-1}] = \ell_t
    $$

4. **FTRL 更新**：记累积估计损失 $\hat{L}_t = \sum_{s=1}^t \hat{\ell}_s$（$\hat{L}_0 = 0$），FTRL 在流多面体 $\Xi$ 上维护主迭代点：

    $$
    x_t = \mathop{\mathrm{arg\,min}}_{x \in \Xi} \left\{ \langle x, \hat{L}_{t-1} \rangle + \frac{1}{\eta} \mathscr{R}(x) \right\}
    $$

    其中正则函数取非归一化负熵（约定 $0 \ln 0 = 0$）：

    $$
    \mathscr{R}(x) = \sum_{j=1}^m x_j \ln x_j
    $$

我们的目标是控制相对于事后最优固定路径（等价于 $\Xi$ 中最优固定点 $x^\star$）的期望静态悔界（Static Regret）：
$$
R_T := \max_{x^\star \in \Xi} \mathbb{E}\left[ \sum_{t=1}^T \langle \ell_t, X_t - x^\star \rangle \right]
$$

下面先给出基于**显式均匀探索 + 全局 $L_1 / L_\infty$ 强凸性（Pinsker + Hölder）**的证明，随后在第 3 节给出利用**负熵局部范数（二阶曲率抵消方差）**直接取得最优 $\tilde{O}(\sqrt{T})$ regret bound 的紧证明。

## 2. Proof via Explicit Exploration & Global $L_1 / L_\infty$ Bound

### 2.1 探索混合与无偏归约

在全局 $L_1 / L_\infty$ 分析框架中，我们需要控制估计器的无穷范数 $\Vert \hat{\ell}_t \Vert_\infty$。若直接令 $\tilde{x}_t = x_t$，某些边的采样概率 $x_{t, e}$ 可能任意接近 $0$，导致 $\hat{\ell}_e(t) = \ell_{t, e} / x_{t, e}$ 无上界。

为此引入显式探索分布 $\mu_0 \in \Xi$：由于每条边 $e \in \mathcal{E}$ 至少属于一条路径 $\rho^{(e)} \in \mathcal{P}$，取 $\mu_0 = \frac{1}{m} \sum_{e=1}^m \chi(\rho^{(e)}) \in \Xi$，则每条边在 $\mu_0$ 下都有严格正覆盖概率：
$$
\mu_{0, e} \ge p_{\min} \ge \frac{1}{m}, \quad \forall e \in \mathcal{E}
$$
给定探索率 $\gamma \in (0, 1)$，令第 $t$ 轮实际采样流向量为混合分布：
$$
\tilde{x}_t = (1 - \gamma) x_t + \gamma \mu_0 \in \Xi
$$
此时对任意边 $e$ 恒有 $q_e(t) = \tilde{x}_{t, e} \ge \gamma p_{\min} > 0$，因此估计器满足确定性一致上界：
$$
\Vert \hat{\ell}_t \Vert_\infty \le G := \frac{C_{\max}}{\gamma p_{\min}}
$$

现在将真实 regret bound 归约到 FTRL 主序列 $\{x_t\}$ 上。由采样无偏性 $\mathbb{E}[X_t \mid \mathcal{F}_{t-1}] = \tilde{x}_t$ 及全期望公式：
$$
\mathbb{E}\left[\sum_{t=1}^T \langle \ell_t, X_t - x^\star \rangle\right] = \mathbb{E}\left[\sum_{t=1}^T \langle \ell_t, \tilde{x}_t - x^\star \rangle\right]
$$
注意到 $\tilde{x}_t - x^\star = (x_t - x^\star) + \gamma(\mu_0 - x_t)$，且 $\ell_t \ge 0, x_t \ge 0$，故探索偏差满足 $\langle \ell_t, \mu_0 - x_t \rangle \le \langle \ell_t, \mu_0 \rangle \le \Vert \ell_t \Vert_\infty \Vert \mu_0 \Vert_1 \le B C_{\max}$。另一方面，由于 $x_t$ 是 $\hat{L}_{t-1}$ 的确定性函数，它对 $\mathcal{F}_{t-1}$ 可测；由条件无偏性质与全期望公式（塔性质）：
$$
\mathbb{E}[\langle \ell_t, x_t - x^\star \rangle] = \mathbb{E}\Big[\mathbb{E}[\langle \hat{\ell}_t, x_t - x^\star \rangle \mid \mathcal{F}_{t-1}]\Big] = \mathbb{E}[\langle \hat{\ell}_t, x_t - x^\star \rangle]
$$
联立两步，得到：
$$
\mathbb{E}\left[\sum_{t=1}^T \langle \ell_t, X_t - x^\star \rangle\right] \le \mathbb{E}\left[\sum_{t=1}^T \langle \hat{\ell}_t, x_t - x^\star \rangle\right] + \gamma B C_{\max} T
$$

接下来只需对样本路径上的 FTRL 伪 regret bound  $\sum_{t=1}^T \langle \hat{\ell}_t, x_t - x^\star \rangle$ 给出上界。定义第 $t$ 轮 FTRL 目标函数：
$$
F_t(x) = \langle x, \hat{L}_{t-1} \rangle + \frac{1}{\eta} \mathscr{R}(x), \qquad x_t = \mathop{\mathrm{arg\,min}}_{x \in \Xi} F_t(x)
$$
根据标准的 **FTL-BTL 引理**（对 $F_t(x_t) \le F_t(x_{t+1})$ 裂项求和并用 $F_{T+1}(x_{T+1}) \le F_{T+1}(x^\star)$），有：
$$
\sum_{t=1}^T \langle \hat{\ell}_t, x_t - x^\star \rangle \le \frac{\mathscr{R}(x^\star) - \mathscr{R}(x_1)}{\eta} + \sum_{t=1}^T \langle \hat{\ell}_t, x_t - x_{t+1} \rangle
$$

### 2.2 直径项上界

对任意 $x \in \Xi$，有 $0 \le x_j \le 1$，故 $x_j \ln x_j \le 0$，即 $\mathscr{R}(x^\star) \le 0$。

另一方面，根据函数 $\phi(u) = u \ln u$ 在 $[0, \infty)$ 上的凸性（Jensen 不等式），令 $s = \Vert x_1 \Vert_1 \in [1, B]$，有：
$$
\mathscr{R}(x_1) = m \sum_{j=1}^m \frac{1}{m} \phi(x_{1, j}) \ge m \phi\left(\frac{s}{m}\right) = s \ln \frac{s}{m} = s \ln s - s \ln m \ge -s \ln m \ge -B \ln m
$$
（其中 $s \ln s \ge 0$ 用到了 $s \ge 1$。）因此直径项满足：
$$
\frac{\mathscr{R}(x^\star) - \mathscr{R}(x_1)}{\eta} \le \frac{B \ln m}{\eta}
$$

### 2.3 稳定项上界

考查负熵正则 $\mathscr{R}$ 诱导的 Bregman 散度（非归一化 KL 散度）：
$$
B_{\mathscr{R}}(x \| y) := \mathscr{R}(x) - \mathscr{R}(y) - \langle \nabla \mathscr{R}(y), x - y \rangle = \sum_{j=1}^m \left( x_j \ln \frac{x_j}{y_j} - x_j + y_j \right)
$$
利用标量不等式（可由 $(u \ln u)'' = 1/u \ge \frac{1}{\max(u, 1)} \ge \frac{1}{u+1}$ 在 $1$ 处作二阶 Taylor 展开直接得到）：
$$
u \ln u - u + 1 \ge \frac{(u - 1)^2}{2(u + 1)}, \quad \forall u > 0
$$
令 $u = x_j / y_j$ 并两边同乘 $y_j > 0$，有：
$$
x_j \ln \frac{x_j}{y_j} - x_j + y_j \ge \frac{(x_j - y_j)^2}{2(x_j + y_j)}
$$
对 $j = 1, \dots, m$ 求和，即得：
$$
B_{\mathscr{R}}(x \| y) \ge \frac{1}{2} \sum_{j=1}^m \frac{(x_j - y_j)^2}{x_j + y_j}
$$
根据带权的 Cauchy–Schwarz 不等式，对任意实数 $a_j$ 与正权重 $w_j > 0$，有：
$$
\left(\sum_{j=1}^m |a_j|\right)^2 \le \left(\sum_{j=1}^m \frac{a_j^2}{w_j}\right)\left(\sum_{j=1}^m w_j\right)
$$
取 $a_j = x_j - y_j$、$w_j = x_j + y_j$（对 $x_j = y_j = 0$ 的坐标该项为 $0$，直接略去），得到：
$$
\|x - y\|_1^2 = \left(\sum_{j=1}^m |x_j - y_j|\right)^2 \le \left(\sum_{j=1}^m \frac{(x_j - y_j)^2}{x_j + y_j}\right)\left(\sum_{j=1}^m (x_j + y_j)\right)
$$
从而得到流多面体 $\Xi$ 上的广义 Pinsker 不等式（$\mathscr{R}$ 关于 $\|\cdot\|_1$ 为 $\frac{1}{2B}$-强凸）：
$$
B_{\mathscr{R}}(x \| y) \ge \frac{1}{2} \cdot \frac{\|x - y\|_1^2}{\|x\|_1 + \|y\|_1} \ge \frac{\|x - y\|_1^2}{4B}
$$

接着推导 FTRL 的一步稳定性不等式（One-step Inequality）：由 $x_t$ 极小化 $F_t$、$x_{t+1}$ 极小化 $F_{t+1} = F_t + \langle \hat{\ell}_t, \cdot \rangle$ 的一阶最优性条件，有
$$
F_t(x_{t+1}) - F_t(x_t) \ge \frac{1}{\eta} B_{\mathscr{R}}(x_{t+1} \| x_t) \ge 0, \qquad F_{t+1}(x_t) - F_{t+1}(x_{t+1}) \ge \frac{1}{\eta} B_{\mathscr{R}}(x_t \| x_{t+1})
$$
两式相加消去 $F_t$，即得（事实上若同时保留两项 $B_{\mathscr{R}}$ 还可将后续常数 $4$ 进一步收紧为 $2$）：
$$
B_{\mathscr{R}}(x_t \| x_{t+1}) \le \eta \langle \hat{\ell}_t, x_t - x_{t+1} \rangle
$$
结合 Hölder 不等式 $\langle \hat{\ell}_t, x_t - x_{t+1} \rangle \le \|\hat{\ell}_t\|_\infty \|x_t - x_{t+1}\|_1$，有：
$$
\frac{\|x_t - x_{t+1}\|_1^2}{4B} \le B_{\mathscr{R}}(x_t \| x_{t+1}) \le \eta \|\hat{\ell}_t\|_\infty \|x_t - x_{t+1}\|_1 \implies \|x_t - x_{t+1}\|_1 \le 4 \eta B \|\hat{\ell}_t\|_\infty
$$
代回 Hölder 不等式，得到单步稳定项上界：
$$
\langle \hat{\ell}_t, x_t - x_{t+1} \rangle \le 4 \eta B \|\hat{\ell}_t\|_\infty^2 \le 4 \eta B G^2
$$

### 2.4 合并与参数调优

将直径项与稳定项代回 FTL-BTL 引理，得到：
$$
\sum_{t=1}^T \langle \hat{\ell}_t, x_t - x^\star \rangle \le B \left( \frac{\ln m}{\eta} + 4 \eta G^2 T \right)
$$
取平衡两项的步长 $\eta = \sqrt{\frac{\ln m}{4 T G^2}}$，则上式右端化为 $4 B G \sqrt{T \ln m}$。将 $G = \frac{C_{\max}}{\gamma p_{\min}}$ 代回，并加上 2.1 节的探索偏差项 $\gamma B C_{\max} T$，总期望 regret bound 满足：
$$
R_T \le \gamma B C_{\max} T + \frac{4 B C_{\max} \sqrt{T \ln m}}{\gamma p_{\min}}
$$
进一步选取探索率 $\gamma = \min\left\{1,\, \left(\frac{4 \sqrt{\ln m}}{p_{\min} \sqrt{T}}\right)^{1/2}\right\}$（并代入 $p_{\min} \ge \frac{1}{m}$），当 $T \ge 16 m^2 \ln m$ 时可得亚线性 regret bound：
$$
R_T \le 4 B C_{\max} p_{\min}^{-1/2} (\ln m)^{1/4} T^{3/4} \le 4 B C_{\max} \sqrt{m}\, (\ln m)^{1/4} T^{3/4} = \tilde{O}\big(B C_{\max} \sqrt{m}\, T^{3/4}\big)
$$

> **注：在相同框架下改进到 $\tilde{O}(T^{2/3})$**
>
> 上面直接使用了最坏上界 $\|\hat{\ell}_t\|_\infty^2 \le G^2 \propto \gamma^{-2}$。若在 $\langle \hat{\ell}_t, x_t - x_{t+1} \rangle \le 4\eta B \|\hat{\ell}_t\|_\infty^2$ 处**先对条件期望求界**，利用 $\|\hat{\ell}_t\|_\infty^2 \le \sum_{e=1}^m \hat{\ell}_e(t)^2$，则有：
> $$
> \mathbb{E}\left[\|\hat{\ell}_t\|_\infty^2 \;\Big|\; \mathcal{F}_{t-1}\right] \le \sum_{e=1}^m \mathbb{E}\left[\frac{\ell_{t, e}^2}{q_e(t)^2}\mathbf{1}\{e \in \rho_t\} \;\Big|\; \mathcal{F}_{t-1}\right] = \sum_{e=1}^m \frac{\ell_{t, e}^2}{q_e(t)} \le \frac{m C_{\max}^2}{\gamma p_{\min}}
> $$
> 此时 $1/\gamma^2$ 降为 $1/\gamma$，regret bound 变为：
> $$
> R_T \le \gamma B C_{\max} T + B \left( \frac{\ln m}{\eta} + \frac{4 \eta m C_{\max}^2 T}{\gamma p_{\min}} \right)
> $$
> 依次取最优 $\eta = \sqrt{\frac{\gamma p_{\min} \ln m}{4 m C_{\max}^2 T}}$ 与 $\gamma = \min\left\{1,\, \left(\frac{4 m \ln m}{p_{\min} T}\right)^{1/3}\right\}$（配合 $p_{\min} \ge 1/m$），即可将阶数从 $O(T^{3/4})$ 推进到：
> $$
> R_T = O\Big( B C_{\max} (m^2 \ln m)^{1/3} T^{2/3} \Big)
> $$

## 3. 更紧的局部范数证明：直达最优 $\tilde{O}(\sqrt{T})$

为什么前面的证明即便精细取期望也只能停在 $O(T^{2/3})$？根源在于 2.3 节用广义 Pinsker 不等式将负熵的坐标曲率 $\nabla^2 \mathscr{R}(x) = \mathrm{diag}(1/x_1, \dots, 1/x_m)$ 粗暴压成了全局常数 $\frac{1}{2B}$：当某条边的概率 $x_{t, e}$ 很小时，估计器方差 $\mathbb{E}[\hat{\ell}_e(t)^2 \mid \mathcal{F}_{t-1}] = \ell_{t, e}^2 / x_{t, e}$ 很大，但负熵在该坐标上的曲率 $1 / x_{t, e}$ **同样很大**！只要不在中途丢掉坐标级的 Bregman 散度，两者就能精确抵消，**甚至完全不需要显式探索（取 $\gamma = 0$，直接按 $\tilde{x}_t = x_t$ 采样）**。

*（注：由于每条边均在某条有效路径上，存在 $\mu_0 \in \Xi$ 使 $\mu_{0, e} > 0$；而当 $x_e \to 0^+$ 时 $\frac{\partial \mathscr{R}}{\partial x_e} = 1 + \ln x_e \to -\infty$，故在任意有限轮 $t$，极小值点 $x_t$ 严格落在相对内部，满足 $q_e(t) = x_{t, e} > 0$，重要性加权估计器天然良定义。）*

### 3.1 保留 Bregman 负项的紧 FTRL 分解

考察恒等式：
$$
\sum_{t=1}^T \Big( F_t(x_t) - F_{t+1}(x_{t+1}) + \langle \hat{\ell}_t, x_t \rangle \Big) = F_1(x_1) - F_{T+1}(x_{T+1}) + \sum_{t=1}^T \langle \hat{\ell}_t, x_t \rangle
$$
左边每一项改写为 $F_t(x_t) - \big(F_t(x_{t+1}) + \langle \hat{\ell}_t, x_{t+1} \rangle\big) + \langle \hat{\ell}_t, x_t \rangle = \langle \hat{\ell}_t, x_t - x_{t+1} \rangle - \big(F_t(x_{t+1}) - F_t(x_t)\big)$；右边利用 $F_1(x_1) = \frac{1}{\eta}\mathscr{R}(x_1)$ 以及 $F_{T+1}(x_{T+1}) \le F_{T+1}(x^\star) = \langle \hat{L}_T, x^\star \rangle + \frac{1}{\eta}\mathscr{R}(x^\star)$，移项即得：
$$
\sum_{t=1}^T \langle \hat{\ell}_t, x_t - x^\star \rangle \le \frac{\mathscr{R}(x^\star) - \mathscr{R}(x_1)}{\eta} + \sum_{t=1}^T \Big( \langle \hat{\ell}_t, x_t - x_{t+1} \rangle - \big(F_t(x_{t+1}) - F_t(x_t)\big) \Big)
$$
由 $x_t = \mathop{\mathrm{arg\,min}}_{x \in \Xi} F_t(x)$ 的一阶最优性 $\langle \nabla F_t(x_t), x_{t+1} - x_t \rangle \ge 0$，有 $F_t(x_{t+1}) - F_t(x_t) \ge \frac{1}{\eta} B_{\mathscr{R}}(x_{t+1} \| x_t)$。保留这一负项（若将其放松为 $0$ 就退化回 2.1 节的 FTL-BTL 引理），得到：
$$
\sum_{t=1}^T \langle \hat{\ell}_t, x_t - x^\star \rangle \le \frac{\mathscr{R}(x^\star) - \mathscr{R}(x_1)}{\eta} + \sum_{t=1}^T \left( \langle \hat{\ell}_t, x_t - x_{t+1} \rangle - \frac{1}{\eta} B_{\mathscr{R}}(x_{t+1} \| x_t) \right)
$$

### 3.2 局部范数下的单步稳定性与方差抵消

将约束 $x_{t+1} \in \Xi$ 放松到整个正象限 $\mathbb{R}_{>0}^m$，单步稳定项可按坐标拆解求上确界：
$$
\langle \hat{\ell}_t, x_t - x_{t+1} \rangle - \frac{1}{\eta} B_{\mathscr{R}}(x_{t+1} \| x_t) \le \sup_{x \in \mathbb{R}_{>0}^m} \sum_{e=1}^m \left[ \hat{\ell}_e(t)(x_{t, e} - x_e) - \frac{1}{\eta}\left(x_e \ln \frac{x_e}{x_{t, e}} - x_e + x_{t, e}\right) \right]
$$
对 $x_e$ 求偏导并令其为 $0$：
$$
-\hat{\ell}_e(t) - \frac{1}{\eta} \ln \frac{x_e}{x_{t, e}} = 0 \implies x_e^\star = x_{t, e} e^{-\eta \hat{\ell}_e(t)}
$$
代回上式，交叉项恰好消去：
$$
\sup_{x \in \mathbb{R}_{>0}^m} (\cdots) = \frac{1}{\eta} \sum_{e=1}^m x_{t, e} \left( \eta \hat{\ell}_e(t) - 1 + e^{-\eta \hat{\ell}_e(t)} \right)
$$
注意到边成本非负（$\ell_{t, e} \ge 0$），故 $z := \eta \hat{\ell}_e(t) \ge 0$。利用初等不等式 $e^{-z} \le 1 - z + \frac{1}{2} z^2$（$\forall z \ge 0$），立刻得到局部对偶范数界：
$$
\langle \hat{\ell}_t, x_t - x_{t+1} \rangle - \frac{1}{\eta} B_{\mathscr{R}}(x_{t+1} \| x_t) \le \frac{\eta}{2} \sum_{e=1}^m x_{t, e} \hat{\ell}_e(t)^2
$$

现在对 $\mathcal{F}_{t-1}$ 取条件期望（此时 $q_e(t) = x_{t, e}$），权重 $x_{t, e}$ 与分母 $x_{t, e}^2$ 完美相消：
$$
\mathbb{E}\left[ \sum_{e=1}^m x_{t, e} \hat{\ell}_e(t)^2 \;\Big|\; \mathcal{F}_{t-1} \right] = \sum_{e=1}^m x_{t, e} \cdot \frac{\ell_{t, e}^2}{x_{t, e}^2} \cdot x_{t, e} = \sum_{e=1}^m \ell_{t, e}^2 \le m C_{\max}^2
$$

### 3.3 最优 regret bound（Theorem 3 最终结论）

将直径项上界 $\frac{B \ln m}{\eta}$（2.2 节）与上述单步稳定项期望上界 $\frac{\eta}{2} m C_{\max}^2$ 对 $t = 1, \dots, T$ 求和（这里 $\gamma = 0$，无探索偏差项），得到：
$$
R_T \le \frac{B \ln m}{\eta} + \frac{\eta}{2} m C_{\max}^2 T
$$
取最优步长 $\eta = \sqrt{\frac{2 B \ln m}{m C_{\max}^2 T}}$，即证得 Combinatorial Semi-Bandit 在线最短路的经典 $\tilde{O}(\sqrt{T})$ regret bound（Audibert, Bubeck & Lugosi, 2014）：

> **Theorem 3**：在边数为 $m$、最长简单路径长度不超过 $B$、每轮边成本满足 $\ell_t \in [0, C_{\max}]^m$ 的 semi-bandit 在线最短路问题中，采用非归一化负熵正则的 FTRL 算法（无需显式探索，取 $\eta = \sqrt{\frac{2 B \ln m}{m C_{\max}^2 T}}$），其 $T$ 轮期望静态悔界满足：
> $$
> R_T \le C_{\max} \sqrt{2 B m T \ln m}
> $$

对比两条路线可以看到：全局强凸性（Pinsker + Hölder）只能给出与正则曲率脱钩的粗界，迫使算法引入 $\gamma$-探索并在探索与方差之间妥协（$O(T^{3/4})$ 或 $O(T^{2/3})$）；而**让正则函数的局部 Hessian 精确匹配重要性加权估计器的方差结构**，正是 Bandit FTRL / OMD 能够去掉显式探索并达到 $\Theta(\sqrt{T})$ 最优阶的核心机制。






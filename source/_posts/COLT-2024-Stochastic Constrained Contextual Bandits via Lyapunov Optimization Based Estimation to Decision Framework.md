---
title: Stochastic Constrained Contextual Bandits via Lyapunov Optimization Based Estimation to Decision Framework
date: 2026-01-09
tags: [bandits]
categories: [Literature Review]
math: true
---

2026 年初建了坑没写完，后来把这篇 COLT 2024 论文重新理顺并补全了笔记。

[该研究](https://proceedings.mlr.press/v247/guo24a.html)（Hengquan Guo & Xin Liu, COLT 2024）研究了一般函数可实现性（general realizability）假设下的随机带约束上下文老虎机（Stochastic Constrained Contextual Bandits, CCB）问题，提出将 **Lyapunov 漂移优化** 与 **逆间隙加权（SquareCB）** 融合的统一框架 **LOE2D**，在无需任何环境先验信息（如 Slater 常数）的前提下，同时给出了一般 CCB、松弛 Slater 条件以及背包约束（CBwK）下的近优 Regret 与 Violation 界。

<!--more-->

# 背景与核心贡献

在带一般长期约束的上下文老虎机问题中，大多数早期工作局限于线性假设或单一约束类型（如背包约束 BwK、公平约束、保守约束）。近年来，将上下文老虎机归约到**在线回归预言机（online regression oracles）**（以 SquareCB 为代表）成为兼顾一般函数类与计算效率的主流路线。本文最直接的前置工作有两篇：

- **Han et al. (2023)（`SquareCBwK`）**：在一般可实现性下用回归预言机解决上下文背包问题（CBwK），但仅适用于非负代价的背包约束，且需要专门设计模块去学习离线最优值以设定学习率。
- **Slivkins et al. (2023)（`LagrangeCBwLC`）**：支持可正可负的通用长期约束（同时覆盖 packing 与 covering 约束），一般情形下达到 $\tilde O(T^{3/4}U^{1/4})$；若额外满足 Slater 条件，可改进至 $\tilde O(\sqrt{TU})$。但它存在**两个核心限制**：
  1. 需要**提前知道 Slater 常数（可行余量）$\varepsilon$** 来设定学习率/权衡因子；
  2. 改进后的界只在**常数余量 $\varepsilon = \Omega(1)$**（对应大预算 $B = \Omega(T)$）时有意义，面对小预算 $B = o(T)$ 或渐近消失的余量 $\varepsilon = o(1)$ 时失效。

本文提出单一统一算法 **LOE2D**，**不依赖任何先验信息、不对不同场景单独调参**，同时在三个场景下取得如下理论结果（其中 $U$ 为在线回归预言机的累计平方误差上界）：

| 算法 | 一般 CCB（Regret & Vio） | CCB + Slater 条件（Regret & Vio） | CBwK Regret |
| :--- | :---: | :---: | :---: |
| **LOE2D（本文）** | $\tilde O(T^{3/4}U^{1/4})$ | $\tilde O\!\left(\min\left\{\dfrac{\sqrt{TU}}{\varepsilon^2},\, T^{3/4}U^{1/4}\right\}\right)$ | $\tilde O\!\left(\min\left\{\dfrac{\sqrt{TU}}{\varepsilon^2},\, T^{3/4}U^{1/4}\right\}\right)$ |
| `LagrangeCBwLC`（一般设置） | $\tilde O(T^{3/4}U^{1/4})$ | $\tilde O(T^{3/4}U^{1/4})$ | $\times$ |
| `LagrangeCBwLC`（需常数 $\varepsilon$ 且先验已知） | $\times$ | $\tilde O(\sqrt{TU})$ | $\times$ |
| `LagrangeCBwLC`（需定制学习率） | $\times$ | $\times$ | $\tilde O\!\left(\dfrac{\sqrt{TU}}{\varepsilon}\right)$ |
| `SquareCBwK`（需学习最优值） | $\times$ | $\times$ | $\tilde O\!\left(\dfrac{\sqrt{TU}}{\varepsilon}\right)$ |

> 可以看到，LOE2D 的核心价值在于**通用性与无先验（prior-free）**：它允许 Slater 余量松弛到 $\varepsilon = \Omega(\sqrt{U/T})$，并且随着 $\varepsilon$ 从 $\Omega(1)$ 退化到 $o(1)$，理论界会在 $\tilde O(\sqrt{TU})$ 与 $\tilde O(T^{3/4}U^{1/4})$ 之间**自动平滑插值**；在 CBwK 上无需修改算法即可直接适用，仅在 $\varepsilon$ 依赖上多出一个 $1/\varepsilon$ 因子（后文会解释这个 gap 的数学来源）。

# 问题模型

随机带约束上下文老虎机由四元组 $\{\mathcal X, \mathcal A, \mathcal F, \mathcal G\}$ 描述：上下文空间 $\mathcal X$、有限动作集 $\mathcal A$（记 $A = |\mathcal A|$）、奖励函数类 $\mathcal F$ 和代价函数类 $\mathcal G$。正文以单约束为例，结论可直接推广到多维约束。

第 $t = 1, \dots, T$ 轮交互流程如下：
1. 环境从未知分布 $\mathbb P(\cdot)$ 中 i.i.d. 采样并揭示上下文 $x_t \in \mathcal X$（注意：与后续某些工作不同，**本文不需要知道 $\mathbb P(\cdot)$**）；
2. 学习者按策略 $\pi_t: \mathcal X \to [0,1]^A$ 选择动作 $a_t \in \mathcal A$；
3. 环境反馈带噪随机奖励 $r_t(a_t) \in [0, F]$ 与带噪随机代价 $c_t(a_t) \in [-G, G]$（假设 $F, G \ge 1$）。

优化目标为在长期期望约束下最大化累计期望奖励：
$$
\max_\pi \; \mathbb E\!\left[\sum_{t=1}^T f(x_t, \pi(x_t))\right] \quad \text{s.t.} \quad \mathbb E\!\left[\sum_{t=1}^T g(x_t, \pi(x_t))\right] \le 0
$$
由于 $g(x_t, \cdot)$ 可正可负，该形式同时覆盖了常见约束类型：
- **背包约束（Knapsack）**：$g(x_t, a) = c(x_t, a) - B/T$（其中 $c(x,a) \ge 0$）；
- **保守约束（Conservative）**：$g(x_t, a) = \xi \cdot f(x_t, \pi_b(x_t)) - f(x_t, a)$，要求收益不低于基线策略 $\pi_b$ 的 $\xi \in (0,1)$ 倍；
- **公平约束（Fairness）**：$g(x_t, a) = \xi_a - \mathbb I(a_t = a)$，要求动作 $a$ 的平均选择比例不低于 $\xi_a \in (0,1)$。

**性能指标**：对比离线松弛问题的最优策略 $\pi^*$ 及其最优值 $\nu^*$：
$$
\max_\pi \; \mathbb E_{a\sim\pi}[f(x,a)] \quad \text{s.t.} \quad \mathbb E_{a\sim\pi}[g(x,a)] \le 0
$$
定义（伪）遗憾与约束违背：
$$
\mathcal R(T) := T\nu^* - \mathbb E\!\left[\sum_{t=1}^T f(x_t, a_t)\right], \qquad \mathcal V(T) := \mathbb E\!\left[\sum_{t=1}^T g(x_t, a_t)\right]
$$
（在 CBwK 场景中，预算耗尽后交互即“硬停止”，因此 $\mathcal V(T) \equiv 0$，只关注 $\mathcal R(T)$。）

## 基本假设（Assumptions）

1. **一般可实现性（Assumption 1）**：存在真实函数 $f \in \mathcal F$ 与 $g \in \mathcal G$，使得对任意 $x\in\mathcal X, a\in\mathcal A$ 有
   $$
   f(x,a) = \mathbb E[r_t(a)\mid x], \qquad g(x,a) = \mathbb E[c_t(a)\mid x]
   $$
2. **在线回归预言机误差界（Assumption 2）**：给定两个平方损失在线回归预言机 $\mathcal R_r, \mathcal R_c$，它们在第 $t$ 轮基于历史轨迹输出估计 $\hat f_t, \hat g_t$，以至少 $1-p$ 的概率（全文取 $p = 1/T^2$）满足
   $$
   \sum_{t=1}^T \big(\hat f_t(x_t, a_t) - f(x_t, a_t)\big)^2 \le U_f(p), \qquad \sum_{t=1}^T \big(g(x_t, a_t) - \hat g_t(x_t, a_t)\big)^2 \le U_g(p)
   $$
   记 $U = U(p) := \max(U_f(p), U_g(p))$。例如对有限函数类，存在在线回归算法达到 $U_f(p) = O(\log(|\mathcal F|/p))$、$U_g(p) = O(\log(|\mathcal G|/p))$。
3. **松弛的 Slater 条件（Assumption 3，可选）**：存在严格可行策略 $\pi_0$ 与正数 $\varepsilon \ge 4\sqrt{U/T}$，使得
   $$
   \mathbb E_{a\sim\pi_0}[g(x,a)] \le -\varepsilon
   $$
   相比 Slivkins et al. (2023) 要求的常数余量 $\varepsilon = \Omega(1)$，这里允许 $\varepsilon = \Omega(\sqrt{U/T})$ 随 $T$ 衰减。

# 算法设计：LOE2D 框架

LOE2D（Lyapunov Optimization Based Estimation to Decision）将排队论中的 **Lyapunov 漂移加惩罚（Drift-plus-Penalty）** 融入了上下文老虎机的 **SquareCB（逆间隙加权, IGW）** 算法中。

### 算法流程

- **初始化**：$Q_1 = 0$，$V = \sqrt{TU\log T}$，$\gamma = A\sqrt{T/U}$，$\beta_1 = 1$（全程不需要任何环境先验）。
- **对每一轮 $t = 1, \dots, T$**：
  1. **Lyapunov 优化指标估计**：调用回归预言机得到 $\hat f_t(x_t, a)$ 和 $\hat g_t(x_t, a)$，构造代理目标（近似“奖励 $-$ 漂移”，也对应拉格朗日函数近似）：
     $$
     \hat L_t(x_t, a) = \hat f_t(x_t, a) - \frac{Q_t}{V}\hat g_t(x_t, a) \tag{3}
     $$
  2. **违背自适应的逆间隙加权决策（Estimation to Decision）**：令贪心动作 $\hat a_t = \arg\max_a \hat L_t(x_t, a)$，按如下分布采样 $a_t \sim \pi_t$：
     $$
     \pi_t(a) = \frac{1}{\eta_t + 2\gamma\beta_t\big(\hat L_t(x_t, \hat a_t) - \hat L_t(x_t, a)\big)} \tag{4}
     $$
     其中 $\eta_t > 0$ 为归一化常数，使得 $\sum_a \pi_t(a) = 1$（显然 $\eta_t \le A$）。
  3. **反馈与回归更新**：观测带噪的 $r_t(a_t)$ 与 $c_t(a_t)$，喂给在线回归预言机 $\mathcal R_r, \mathcal R_c$ 更新。
  4. **虚拟队列与探索参数更新**：
     $$
     Q_{t+1} = \max\big(Q_t + c_t(x_t, a_t),\, 0\big), \qquad \beta_{t+1} = \frac{V}{V + Q_{t+1}} \tag{5}
     $$

### 两个关键设计直觉

1. **无人工上界的虚拟队列 $Q_t$**：$Q_t / V$ 扮演对偶乘子的角色。与 Han et al. (2023)、Slivkins et al. (2023) 将对偶变量约束在缩放后的单纯形内不同，LOE2D **不对 $Q_t$ 设人工上界**，省去了用 $\varepsilon$ 或 $\nu^*$ 设定对偶缩放因子的需求——如果环境满足更强的 Slater 条件，虚拟队列本身会自动维持在较低水平。
2. **违背自适应探索参数 $\beta_t = \frac{V}{V + Q_t}$**：前人工作中 IGW 的探索参数 $\gamma$ 是固定的；LOE2D 额外乘上随 $Q_t$ 动态缩放的 $\beta_t$。直观上，当累计违背 $Q_t$ 较大时，$\hat L_t$ 的量级被 $Q_t/V$ 放大，此时缩小 $\beta_t$ 既平衡了量纲，又避免在高违背时因为过度探索而雪上加霜；在数学证明中，它更是精确消项的关键。

# 理论分析主线

定义二次 Lyapunov 函数与单步漂移：
$$
L_t := \frac12 Q_t^2, \qquad \Delta_t := L_{t+1} - L_t
$$
记历史信息（filtration）为 $\mathcal H_t = [x_t, \hat f_t, \hat g_t, Q_t]$。整篇论文的证明结构非常干净，可以拆成四步走。

## 1. 统一引理：单步“Regret + Lyapunov Drift”（Lemma 4）

**Lemma 4**：在 LOE2D 下，对**任意**策略 $\pi$ 均有
$$
\begin{aligned}
\mathbb E_{a\sim\pi}[f(x_t,a)\mid \mathcal H_t] - \mathbb E_{a_t\sim\pi_t}[f(x_t,a_t)\mid \mathcal H_t] + \frac{1}{V}\mathbb E_{a_t\sim\pi_t}[\Delta_t\mid \mathcal H_t]
&\le \gamma\,\mathbb E_{a_t\sim\pi_t}\!\left[(\hat f_t(x_t,a_t)-f(x_t,a_t))^2 \mid \mathcal H_t\right] \\
&\quad + \gamma\frac{Q_t}{V}\mathbb E_{a_t\sim\pi_t}\!\left[(\hat g_t(x_t,a_t)-g(x_t,a_t))^2 \mid \mathcal H_t\right] \\
&\quad + \mathbb E_{a\sim\pi}\!\left[\frac{Q_t}{V}g(x_t,a)\mid \mathcal H_t\right] + \frac{A}{\gamma\beta_t} + \frac{G^2}{2V}
\end{aligned} \tag{6}
$$

### 证明精髓：为什么 $\beta_t$ 非得取 $\frac{V}{V+Q_t}$？

记无误差的代理指标为 $L_t(x_t, a) := f(x_t, a) - \frac{Q_t}{V}g(x_t, a)$。先把单步代理遗憾拆成三项：
$$
\begin{aligned}
\mathbb E_{a\sim\pi}[L_t(x_t,a)\mid\mathcal H_t] - \mathbb E_{a_t\sim\pi_t}[L_t(x_t,a_t)\mid\mathcal H_t]
&= \underbrace{\mathbb E_{a_t\sim\pi_t}[\hat L_t(x_t,\hat a_t) - \hat L_t(x_t, a_t)\mid \mathcal H_t]}_{\text{① 探索代价}} \\
&\quad + \underbrace{\mathbb E_{a_t\sim\pi_t}[\hat L_t(x_t,a_t) - L_t(x_t,a_t)\mid \mathcal H_t]}_{\text{② 所选动作的估计误差}} \\
&\quad + \underbrace{\mathbb E_{a\sim\pi}[L_t(x_t,a)\mid \mathcal H_t] - \hat L_t(x_t,\hat a_t)}_{\text{③ 基准策略与贪心动作的偏差}}
\end{aligned}
$$
- **① 探索代价**：直接由 IGW 分布 (4) 和 $\eta_t > 0$ 得
  $$
  \sum_a \pi_t(a)\big(\hat L_t(x_t,\hat a_t) - \hat L_t(x_t,a)\big) = \sum_a \frac{\hat L_t(x_t,\hat a_t) - \hat L_t(x_t,a)}{\eta_t + 2\gamma\beta_t(\hat L_t(x_t,\hat a_t) - \hat L_t(x_t,a))} \le \frac{A}{2\gamma\beta_t}
  $$
- **② 所选动作估计误差**：分别对 $f$ 和 $\frac{Q_t}{V}g$ 用 AM-GM 不等式 $ab \le \frac{a^2+b^2}{2}$，直接化为奖励和代价的平方误差项（带线性系数 $\frac{Q_t}{V}$）。
- **③ 基准策略偏差（最巧妙的一步）**：先改写为 $\mathbb E_{a\sim\pi}[L_t(x_t,a) - \hat L_t(x_t,a)] - \mathbb E_{a\sim\pi}[\hat L_t(x_t,\hat a_t) - \hat L_t(x_t,a)]$。
  - 对第一部分分别对 $f$ 和 $\frac{Q_t}{V}g$ 用带权 $\sqrt{\gamma\pi_t(a)}$ 的 AM-GM 不等式，产生平方误差项 $\frac{\gamma}{2}\pi_t(a)(\hat f_t - f)^2 + \frac{Q_t}{V}\frac{\gamma}{2}\pi_t(a)(\hat g_t - g)^2$ 以及余项
    $$
    +\mathbb E_{a\sim\pi}\!\left[\frac{1}{2\gamma\pi_t(a)}\left(1 + \frac{Q_t}{V}\right)\right]
    $$
  - 对第二部分直接反解 IGW 定义 (4)，有 $\hat L_t(x_t,\hat a_t) - \hat L_t(x_t,a) = \frac{1}{2\gamma\beta_t\pi_t(a)} - \frac{\eta_t}{2\gamma\beta_t}$。
  - 两项合并后，所有含 $1/\pi_t(a)$ 的麻烦项系数合为：
    $$
    \frac{1}{2\gamma\pi_t(a)}\left(1 + \frac{Q_t}{V} - \frac{1}{\beta_t}\right)
    $$
    **令 $\beta_t = \frac{V}{V + Q_t}$（即 $\frac{1}{\beta_t} = 1 + \frac{Q_t}{V}$），括号内精准归零！** 而剩下的 $\frac{\eta_t}{2\gamma\beta_t} \le \frac{A}{2\gamma\beta_t}$。

最后，由虚拟队列更新 $Q_{t+1} = \max(Q_t + c_t, 0)$ 易知单步漂移满足
$$
\frac{1}{V}\mathbb E_{a_t\sim\pi_t}[\Delta_t\mid\mathcal H_t] \le \mathbb E_{a_t\sim\pi_t}\!\left[\frac{Q_t}{V}g(x_t,a_t)\mid\mathcal H_t\right] + \frac{G^2}{2V}
$$
将其与上述三项合并，即得 Lemma 4。特别值得注意的是：因为对 $f$ 和 $g$ **分开做 AM-GM** 并配合 $\beta_t$ 消项，上界里只出现**一次项 $Q_t/V$**，而不是 Slivkins et al. (2023) 里的二次对偶项。

## 2. 虚拟队列的任意时刻上界（Lemma 5 & Lemma 6）

有了 Lemma 4，先看看 Regret 和 Violation 与虚拟队列 $Q_t$ 的关系：
- **Violation**：由 $Q_{t+1} \ge Q_t + c_t(x_t,a_t)$ 累加即得
  $$
  \mathcal V(T) = \mathbb E\!\left[\sum_{t=1}^T g(x_t, a_t)\right] \le \mathbb E[Q_{T+1}] \tag{12}
  $$
- **Regret**：在 Lemma 4 中取 $\pi = \pi^*$（满足 $\mathbb E_{a\sim\pi^*}[g(x_t,a)\mid \mathcal H_t] \le 0$），对 $t=1,\dots,T$ 求和，并利用 $-\sum_{t=1}^T \Delta_t = (Q_1^2 - Q_{T+1}^2)/2 \le 0$ 与 $\frac{1}{\beta_t} = 1 + \frac{Q_t}{V} \le 1 + \frac{Q_{\max}}{V}$（其中 $Q_{\max} = \max_{t\in[T]} Q_t$），得到
  $$
  \mathcal R(T) \le \gamma U_f + \gamma\frac{Q_{\max}}{V}U_g + \left(1 + \frac{Q_{\max}}{V}\right)\frac{AT}{\gamma} + \frac{G^2 T}{2V}
  $$
  代入 $V = \sqrt{TU\log T}$、$\gamma = A\sqrt{T/U}$，立刻简化为：
  $$
  \mathcal R(T) \le (2A + G^2)\sqrt{TU} + 2A\frac{Q_{\max}}{\sqrt{\log T}} \tag{15}
  $$

至此，**Regret 和 Violation 全部归约成了同一个核心问题：给虚拟队列 $Q_t$ 证明一个紧的任意时刻（anytime）上界！** 下面分两种情形求解。

### 情形一：无 Slater 条件（仅 Assumption 1–2）

在 Lemma 4 两边乘 $V$ 并取 $\pi = \pi^*$，利用 $|f| \le F$ 得到单步漂移上界：
$$
\mathbb E[\Delta_t\mid \mathcal H_t] \le 2FV + \frac{G^2}{2} + \left(1+\frac{Q_t}{V}\right)\frac{VA}{\gamma} + V\gamma\mathbb E[(\hat f_t - f)^2\mid\mathcal H_t] + \gamma Q_t\mathbb E[(\hat g_t - g)^2\mid\mathcal H_t]
$$
对 $s = 1, \dots, t$ 求和，左边直接望远镜相消为 $\frac12 \mathbb E[Q_{t+1}^2]$。右边只需对 $Q_s$ 套用最粗糙的最坏情况上界 $Q_s \le sG \le TG$，再代入回归预言机误差界 $U$ 以及 $V = \sqrt{TU\log T}$、$\gamma = A\sqrt{T/U}$，可得
$$
\mathbb E[Q_{t+1}^2] = O\!\left(T^{3/2}U^{1/2}(\log T)^{1/2}\right)
$$
由 Jensen 不等式 $\mathbb E[Q_{t+1}] \le \sqrt{\mathbb E[Q_{t+1}^2]}$，立得任意时刻队列界：
$$
\mathbb E[Q_t] = \tilde O(T^{3/4}U^{1/4}), \quad \forall t \in [T]
$$

### 情形二：松弛 Slater 条件（Assumption 1–3）——多步 Lyapunov 漂移分析

当存在严格可行策略 $\pi_0$ 满足 $\mathbb E_{a\sim\pi_0}[g(x,a)] \le -\varepsilon$ 时，在 Lemma 4 中令 $\pi = \pi_0$，单步漂移里会出现期望中的**负漂移项** $-\varepsilon Q_t$。

**为什么单步漂移直接分析会卡住？**
观察单步漂移中 $Q_t$ 的总系数：
$$
\left(\frac{A}{\gamma} - \varepsilon + \gamma\,\mathbb E\!\left[(\hat g_t(x_t,a_t) - g(x_t,a_t))^2 \mid \mathcal H_t\right]\right) Q_t
$$
问题在于 Assumption 2 只保证了**累计**平方误差 $\sum_{t=1}^T (\hat g_t - g)^2 \le U$，并没有限制**单步**的回归误差！在任意单步 $t$，回归误差项完全可能大于 $\varepsilon$，导致单步负漂移无法保证。

**破局关键：把 $\{Q_t\}$ 视作随机过程，做 $K$ 步联合漂移，把总误差摊销到 $K$ 步上（Lemma 5）！**

具体做法：
1. 对 $s = t, \dots, t+K-1$，利用 $Q_s \le Q_t + GK$ 将各步的 $Q_s$ 对齐到 $Q_t$；
2. 对这 $K$ 步累加并乘以 $2$，左边望远镜相消为 $\mathbb E[Q_{t+K}^2 - Q_t^2 \mid \mathcal H_t]$，而右边 $K$ 步的回归误差之和被总误差 $U$ 兜底：
   $$
   \sum_{s=t}^{t+K-1} (\hat g_s(x_s, a_s) - g(x_s, a_s))^2 \le U_g \le U
   $$
   于是 $Q_t$ 前面的系数变成了 $-2\big((\varepsilon - A/\gamma)K - \gamma U\big)$！
3. 令 $\delta := \varepsilon - \frac{A}{\gamma} - \frac{\gamma U}{K}$，选择步长
   $$
   K = \frac{2\gamma U}{\varepsilon}
   $$
   结合 $\frac{A}{\gamma} = \sqrt{U/T}$ 与 Assumption 3 的 $\varepsilon \ge 4\sqrt{U/T}$，恰好保证 $\delta = \frac{\varepsilon}{2} - \sqrt{\frac{U}{T}} \ge \frac{\varepsilon}{4} > 0$，从而建立**多步负漂移不等式**（Lemma 5）：
   $$
   \mathbb E\!\left[Q_{t+K}^2 - Q_t^2 \mid \mathcal H_t\right] \le -2K\delta Q_t + C_0(KV + \gamma VU + \gamma KU) \tag{13}
   $$
4. **转为高概率上界**：当 $Q_t \ge \theta := \frac{K\delta}{2} + \frac{C_0(KV + \gamma VU + \gamma KU)}{K\delta}$ 时，上式可配方为 $\mathbb E[Q_{t+K}^2 \mid \mathcal H_t] \le \left(Q_t - \frac{K\delta}{2}\right)^2$，开根号配合 Jensen 不等式即得线性多步负漂移：
   $$
   \mathbb E[Q_{t+K} - Q_t \mid \mathcal H_t] \le -\frac{K\delta}{2}
   $$
   又因为单步增量有界 $|Q_{t+1} - Q_t| \le G$，直接套用排队论中的经典尾界引理（Yu et al., 2017, Lemma 5；即本文 Lemma 7），取失效率 $\mu = 1/T^2$，立即推出：以至少 $1 - 1/T^2$ 的概率，对任意 $t \in [T]$ 均有
   $$
   Q_t \le O\!\left(\frac{K\log T}{\delta}\right) = \tilde O\!\left(\frac{\sqrt{TU}}{\varepsilon^2}\right) \tag{14}
   $$

> **为什么会多出一个 $1/\varepsilon$ 的 gap？**
> 为了摊销回归误差 $\gamma U$，多步漂移步长必须选到 $K = \Theta(\gamma U / \varepsilon) = \Theta(\sqrt{TU}/\varepsilon)$；而现成的 Lemma 7 在多步漂移步长为 $K$、负漂移速率为 $\delta = \Theta(\varepsilon)$ 时，给出的是 $O(K\log T / \delta) = O(K\log T / \varepsilon)$ 的上界，两个 $1/\varepsilon$ 一乘就成了 $1/\varepsilon^2$。如果未来能改进漂移尾界引理使其达到 $O(K)$ 而非 $O(K/\varepsilon)$，就能彻底补上这个 $1/\varepsilon$ 的 gap。

## 3. Regret 与 Violation 界（Theorem 1）

综合上述两种情形得到 **Lemma 6**（无 Slater 时 $\mathbb E[Q_t] = \tilde O(T^{3/4}U^{1/4})$；有松弛 Slater 时高概率 $Q_t = \tilde O(\sqrt{TU}/\varepsilon^2)$，同时仍受最坏情况 $\tilde O(T^{3/4}U^{1/4})$ 兜底）。直接代入式 (12) 和式 (15)，立刻得到 **Theorem 1** 的全部 CCB 结论：
- 仅 Assumption 1–2：$\mathcal R(T) = \tilde O(T^{3/4}U^{1/4})$，$\mathcal V(T) = \tilde O(T^{3/4}U^{1/4})$；
- 增加松弛 Slater 条件（Assumption 3）：
  $$
  \mathcal R(T),\ \mathcal V(T) = \tilde O\!\left(\min\left\{\frac{\sqrt{TU}}{\varepsilon^2},\, T^{3/4}U^{1/4}\right\}\right)
  $$

## 4. 无需修改，直接覆盖 CBwK（Section 4.4）

在上下文背包问题（CBwK）中，总预算为 $B$，轮均预算 $b := B/T$，代价函数定义为 $g(x,a) = c(x,a) - b$，一旦累计消耗达到 $B$ 就在停时 $\tau$ **硬停止**。

LOE2D 无需做任何算法修改，只需将总遗憾拆为“停时前”与“停时后”两段：
$$
\mathcal R(T) := T\nu_b^* - \mathbb E\!\left[\sum_{t=1}^\tau f(x_t, a_t)\right] = \underbrace{\mathbb E\!\left[\sum_{t=1}^\tau \big(f(x_t, \pi_b^*(x_t)) - f(x_t, a_t)\big)\right]}_{\text{停时前 regret}} + \underbrace{\mathbb E[(T-\tau)\nu_b^*]}_{\text{停时后 regret}}
$$
1. **停时前 regret**：直接把 Lemma 4 对 $t=1,\dots,\tau$ 求和，与一般 CCB 的推导完全一致，由 $Q_{\max}$ 控住；
2. **停时后 regret**：由虚拟队列更新 $Q_{t+1} = \max(Q_t + c_t - b, 0)$ 递推得 $Q_{\tau+1} + \tau b \ge \sum_{t=1}^\tau c(x_t, a_t)$，再结合停时定义 $\sum_{t=1}^\tau c(x_t, a_t) \ge B = Tb$，立刻得到
   $$
   Q_{\tau+1} + \tau b \ge Tb \implies T - \tau \le \frac{Q_{\tau+1}}{b} \implies \mathbb E[(T-\tau)\nu_b^*] \le \frac{\nu_b^*}{b}\mathbb E[Q_{\tau+1}]
   $$
3. **自动满足 Slater 条件**：因为 CBwK 中存在零消耗的空臂（null arm）$a_0$，选 $\pi_0(a_0)=1$ 天然满足 $\mathbb E[c(x,a) - b] = -b$，即 Assumption 3 自动成立且 $\varepsilon = b$！又由 $\nu_b^* = \Theta(b)$，直接套用 Lemma 6 即得
   $$
   \mathcal R(T) = \tilde O\!\left(\min\left\{\frac{\sqrt{TU}}{\varepsilon^2},\, T^{3/4}U^{1/4}\right\}\right)
   $$

# 小结与值得借鉴的巧妙之处

回头通读全篇，这篇论文最值得回味的几个巧思可以总结为四点：

1. **$\beta_t = \frac{V}{V+Q_t}$ 的精准代数消项**：把 SquareCB 的 IGW 搬到带约束问题时，最容易出现对偶变量的二次项（如 $Q_t^2$）导致界爆炸。作者把奖励和加权代价拆开做 AM-GM，再用 $\frac{1}{\beta_t} = 1 + \frac{Q_t}{V}$ 恰好把 $1/\pi_t(a)$ 前面的系数消成 $0$，让整个 Lemma 4 里只保留线性的 $Q_t/V$，设计既优雅又克制。
2. **不做对偶截断，换取真正的“无先验自适应”**：前人把对偶变量投影到依赖 $\varepsilon$ 或 $\nu^*$ 的区间上，结果算法必须提前知道环境常数；LOE2D 放开虚拟队列 $Q_t$，在算法层面完全不碰 $\varepsilon$，把“有没有 Slater 条件、$\varepsilon$ 有多大”全部交给理论分析去自适应捕获，从而用一个算法吃通所有场景。
3. **多步 Lyapunov 漂移摊销在线回归误差**：在线回归预言机只保证*累计*误差 $\le U$，无法支撑排队论里传统的*单步*负漂移论证。通过选定与 $1/\varepsilon$ 成正比的窗口 $K = 2\gamma U / \varepsilon$ 做多步联合漂移，把总误差摊销到 $K$ 步上压出净负漂移，是个非常通用的技术套路，可以迁移到很多带学习误差的在线约束控制问题里。
4. **“硬停损失 $\le \frac{\nu_b^*}{b}Q_{\tau+1}$”的极简转化**：仅用一行队列不等式就把 CBwK 里最棘手的提前停时损失归约到虚拟队列上界，直接复用前面的所有证明。

**局限与后续演进**：
- 本文在有 Slater 条件时存在 $1/\varepsilon^2$（相比下界猜想的 $1/\varepsilon$ 多出一个 $1/\varepsilon$ gap），且在无 Slater 条件时仍停留在 $\tilde O(T^{3/4}U^{1/4})$。
- 值得一提的是，同一脉络的后续工作 [Triple-Optimistic Learning (ICML 2025)](/2026/01/25/ICML-2025-Triple-Optimistic-Learning-for-Stochastic-Contextual-Bandits-with-General-Constraints/) 通过在虚拟队列更新中加入“乐观外推/动量修正项”并改用 KL 正则 OMD，把单步二次项化成了望远镜差分项，从而在假设已知上下文分布 $P(\cdot)$ 与单边置信界预言机的前提下，彻底摆脱了 Slater 条件并将界推进到了 $\tilde O(\sqrt T)$。两篇对照着看，能非常清楚地看到“Lyapunov Drift-plus-Penalty 在带约束 contextual bandits 中的演进脉络”。

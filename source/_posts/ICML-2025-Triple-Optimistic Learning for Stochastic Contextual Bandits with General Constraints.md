---
title: Triple-Optimistic Learning for Stochastic Contextual Bandits with General Constraints
date: 2026-01-25
tags: [bandits]
categories: [Literature Review]
math: true
---

2025 年读这篇论文，阅读笔记没收尾，一年后用 Gemini 帮我把没写完的补上了。

<!--more-->

# 背景与核心贡献

在带一般长期约束的上下文老虎机问题中，此前最接近的工作在理论界上都受限于 **Slater 条件**（存在严格可行策略，松弛量为 $\delta>0$）：

- **Slivkins et al. (2023)**：需要 Slater 条件且**已知 $\delta$**，得到 $\tilde O(\sqrt T / \delta)$ 的 Regret 和 Violation；
- **Guo & Liu (2024)**：去掉了 $\delta$ 的先验知识，在无 Slater 条件时仅能做到 $\tilde O(T^{3/4})$；即使 Slater 条件成立，也只能做到 $\tilde O(\sqrt T / \delta^2)$；
- **Bernasconi et al. (2024a)**：在无上下文 MAB 中去掉 Slater 条件做到了 $\tilde O(\sqrt T)$，但每轮需要构造安全决策集并解线性规划（LP），计算开销大，且难以推广到 contextual setting。

当约束很紧（$\delta \to 0$）时，$1/\delta$ 的依赖在理论和实践上都非常致命。本文的核心贡献就是通过 **$\text{Optimistic}^3$** 彻底去掉了对 Slater 条件的依赖，直接把一般约束的界推进到 $\tilde O(\sqrt T)$：

| 文献 | 一般约束 Regret / Violation | 背包约束 (CBwK) Regret | 无需 Slater 条件 / 无需已知 $\delta$ |
| :--- | :--- | :--- | :---: |
| **$\text{Optimistic}^3$（本文）** | $\tilde O(\sqrt T),\ \tilde O(\sqrt T)$ | $\tilde O\big((1+\frac{\nu^*}{b})\sqrt T\big)$ | ✓ / ✓ |
| Slivkins et al. (2023) | $\tilde O(\frac{\sqrt T}{\delta}),\ \tilde O(\frac{\sqrt T}{\delta})$ | $O\big((1+\frac{\nu^*}{b})\sqrt T\big)$ | ✗ / ✗ |
| Guo & Liu (2024)（无 Slater） | $\tilde O(T^{3/4}),\ \tilde O(T^{3/4})$ | × | ✓ / ✓ |
| Guo & Liu (2024)（有 Slater） | $\tilde O(\frac{\sqrt T}{\delta^2}),\ \tilde O(\frac{\sqrt T}{\delta^2})$ | $O\big((1+\frac{\nu^*}{b^2})\sqrt T\big)$ | ✗ / ✓ |
| Chzhen et al. (2024) | × | $O\big((1+\frac{\nu^*}{\delta b})\sqrt T\big)$ | ✗ / ✗ |
| Guo & Liu (2025) | × | $O\big((1+\frac{\nu^*}{\delta b})\sqrt T\big)$ | ✗ / ✓ |

---

# 问题模型

问题由 $\{\mathcal X,\mathcal A,\mathcal F,\mathcal G\}$ 描述：上下文集合 $\mathcal X$、有限动作集 $\mathcal A$、奖励函数类 $\mathcal F$、成本函数类 $\mathcal G$。

第 $t$ 轮：观察 $x_t \sim P(\cdot)$（i.i.d.，且论文假设上下文分布 $P$ 已知），选动作 $a_t\in\mathcal A$，得到随机奖励 $r_t(x_t,a_t)\in[0,1]$ 与随机成本 $c_t(x_t,a_t)\in[-1,1]$（正文以单约束为例，结果易推广至多约束）。

策略 $\pi: \mathcal X \to \Delta(\mathcal A)$ 将上下文映射到动作空间上的概率单纯形：
$$
\Delta(\mathcal A)
=\Big\{ p\in\mathbb R^{|\mathcal A|}\; :\ p_a\ge 0\; \forall a\in\mathcal A,\; \sum_{a\in\mathcal A} p_a = 1 \Big\}
$$

问题建模：
$$
\begin{aligned}
\max_\pi \quad & \sum_{t=1}^T r_t(x_t,a_t) \\
\text{s.t.} \quad & \sum_{t=1}^T c_t(x_t,a_t)\le 0
\end{aligned}
$$

论文随后讨论了可补充背包（Replenishable Knapsack）、最小选择公平性（Min-selection Fairness）和群体公平性（Group Fairness）约束如何统一转化到上述形式，大体上和 [Combinatorial Bandits with Linear Constraints Beyond Knapsacks and Fairness](/2026/01/04/NeurIPS-2022-Combinatorial_Bandits_with_Linear_Constraints_Beyond_Knapsacks_and_Fairness/) 里面讲的是一样的。

Regret 的定义还是 pseudo-regret，对比依赖上下文 $x$ 的静态离线最优策略：
$$
\pi^* \triangleq \arg\max_\pi \mathbb E[\langle \pi, f(x)\rangle]\quad
\text{s.t.}\ \mathbb E[\langle \pi, g(x)\rangle]\le 0
$$
记最优值 $\nu^*=\mathbb E[\langle\pi^*,f(x)\rangle]$，则：
- **Pseudo-regret**：
$$
\mathcal{R}(T)=T\nu^*-\mathbb E\bigg[\sum_{t=1}^T r_t(x_t,a_t)\bigg]
$$
- **Constraint Violation**：
$$
\mathcal{V}(T)=\mathbb E\bigg[\sum_{t=1}^T c_t(x_t,a_t)\bigg]
$$

## 基本假设（Assumptions）

1. **可实现性（Assumption 3.1, Realizability）**：存在真实函数 $f \in \mathcal F$ 与 $g \in \mathcal G$，使得对任意 $x\in\mathcal X, a\in\mathcal A$ 有 $f(x,a) = \mathbb E[r_t(x,a)\mid x]$、$g(x,a) = \mathbb E[c_t(x,a)\mid x]$。
2. **在线回归 Oracle（Assumption 3.2）**：存在两个在线回归 oracle $\{\mathcal O\}_{r,c}$，分别用于 reward 和 cost，它们在每一轮输出估计函数 $\hat f_t(x,a)$（UCB）和 $\check g_t(x,a)$（LCB），以至少 $1-p$ 的概率（记该好事件为 $\mathcal E$）同时满足单边置信界：
$$
0 \le \hat f_t(x,a)-f(x,a)\le 2\varepsilon_t(x,a,p)
$$
$$
0 \le g(x,a)-\check g_t(x,a)\le 2\varepsilon_t(x,a,p)
$$
其中 $p=1/T^2$，且满足平方误差和上界：
$$
\sum_{t=1}^T \|\varepsilon_t(x,a,p)\|_2^2 = O\bigg(\log\Big(\frac{\max(|\mathcal F|,|\mathcal G|)}{p}\Big)\bigg)\tag{\#}
$$
> 这个假设的三个细节（单边性、$p=1/T^2$、平方和 $\tilde O(1)$）在后面 Section 5.2 处理 reward error、$Q_t\langle \pi^*, \check g_t - g\rangle$ 以及相邻成本估计变化量时会全部派上用场。

3. **Slater 条件（Assumption 3.3，本文不需要）**：前人工作常假设存在常数 $\delta > 0$ 与可行策略 $\pi_0$ 满足 $\mathbb E[\langle \pi_0, g(x)\rangle] \le -\delta$。**本文完全去除了该假设**，结果不含任何 $1/\delta$ 项。

---

# 主要思想：$\text{Optimistic}^3$ 框架

所谓“三重乐观（Triple-Optimistic）”，指的是把乐观设计同时融入**参数学习、原始决策、对偶更新**三个环节：

1. **Optimistic Parameter Learning（乐观参数估计）**：利用在线回归 oracle 构造奖励的 UCB 估计 $\hat f_t(x_t, a)$ 和成本的 LCB 估计 $\check g_t(x_t, a)$。
2. **Optimistic Primal Decision（乐观原始决策 / 平滑探索）**：构造乐观代理拉格朗日函数
$$
\hat L_t(x_t,a)=\hat f_t(x_t,a)-Q_t \check g_t(x_t,a)
$$
然后求解带 KL 散度正则的在线镜像下降（OMD）策略更新（$\alpha \ge 2$，均匀初始化 $\pi_0$）：
$$
\pi_t=\arg\max_\pi \langle \pi,\hat L_t(x_t)\rangle-\alpha D(\pi\|\pi_{t-1})
$$
与之前工作中的 greedy 决策或 inverse-gap weighting（IGW）不同，KL 正则让策略演化平滑且**有闭式 Exp3 更新形式**，计算非常高效：
$$
\pi_t(a) = \frac{\pi_{t-1}(a)\exp\big(\frac{1}{\alpha}\hat L_t(x_t,a)\big)}{\sum_{a'\in\mathcal A}\pi_{t-1}(a')\exp\big(\frac{1}{\alpha}\hat L_t(x_t,a')\big)}
$$
3. **Optimistic Dual Update（乐观对偶更新，最核心创新）**：初始化 $Q_1 = 0$，每轮按如下规则更新对偶变量（虚拟队列）：
$$
Q_{t+1}=\Big(Q_t-\mathbb{E}_x\big[\langle\pi_{t-1},\check g_{t-1}(x)\rangle-2\langle\pi_t,\check g_t(x)\rangle\big]\Big)^+
$$
为了看得更直观，可以把它改写成“标准对偶梯度上升 + 动量/乐观修正项”的形式：
$$
Q_{t+1} = \Big(Q_t + \mathbb{E}_x[\langle\pi_t,\check g_t(x)\rangle] + \underbrace{\big(\mathbb{E}_x[\langle\pi_t,\check g_t(x)\rangle] - \mathbb{E}_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]\big)}_{\text{乐观外推 / 动量修正项}}\Big)^+
$$
这个多出来的修正项相当于预测下一步的违约趋势，能平滑对偶变量的震荡，在检测到成本超支时更及时地切回保守策略，也是本文能够**去掉 Slater 条件**的根源。

---

# 理论分析主线

## 1. Regret plus Drift 统一框架（Section 5.1）

首先，想办法用一个不等式把 Regret 和 Violation 统一起来。这里 $Q_t$ 扮演拉格朗日乘子（或虚拟队列）的角色：违约多就变大，满足约束就变小。

### 为什么要引入平移对偶变量 $q_t$？

这里的 primal 变量是策略 $\pi_t$，dual 变量是 $Q_t$。但因为对偶更新规则里同时出现了 $t-1$ 和 $t$ 两步的量，如果直接用 $Q_t$ 做 Lyapunov drift，展开后会出现很难消掉的交叉项。因此作者定义一个**平移对偶变量（shift dual variable）**：
$$
q_t = Q_t-\mathbb E_x[\langle \pi_{t-1},\check g_{t-1}(x)\rangle]
$$
用 $q_t$ 平移后，drift 的代数展开会把相邻两步对齐，使得后面的 Lemma 5.6 / 5.7 能够把交叉项精准压住。

定义对应的 Lyapunov drift：
$$
\Delta_t=\frac12(q_{t+1}^2-q_t^2)
$$
它的好处是求和时可以望远镜相消，只剩末项 $\frac12 q_{T+1}^2$（初值 $Q_1=0$ 且设 $\mathbb E_x[\langle \pi_0, \check g_0(x)\rangle]=0$，故 $q_1=0$）。

接下来的目标就是证明 **Lemma 5.3**（单步统一上界）：
$$
\underbrace{\langle \pi^*-\pi_t,f(x_t)\rangle}_{\text{单步 regret}}
+ \underbrace{\Delta_t}_{\text{约束势能变化}}
\le \text{(学习误差 + 镜像下降望远镜项 + 若干可求和项)}
$$
更具体地，Lemma 5.3 给出（在条件期望 $\mathbb E[\cdot \mid \mathcal H_t]$ 并取全期望后）：
$$
\begin{aligned}
\mathbb E[\langle \pi^*-\pi_t, f(x_t)\rangle] + \mathbb E[\Delta_t]
&\le 2\mathbb E[\|f(x_t)-\hat f_t(x_t)\|] + \mathbb E[Q_t\langle \pi^*, \check g_t(x_t)-g(x_t)\rangle] \\
&\quad + \alpha\mathbb E[D(\pi^*\|\pi_{t-1})-D(\pi^*\|\pi_t)] + \mathbb E[\|\check g_{t-1}(x)-\check g_t(x)\|^2] \\
&\quad + \frac12\Big(\mathbb E[\langle \pi_t, \check g_t(x)\rangle]^2 - \mathbb E[\langle \pi_{t-1}, \check g_{t-1}(x)\rangle]^2\Big)
\end{aligned}
$$
这就是整篇证明的枢纽：**把 regret 和“约束压力增长”锁在同一个不等式里**。下面拆解证明它所依赖的四个关键引理。

---

### Lemma 5.5：Pushback Lemma（处理 Primal OMD 更新）

**引理**：设 $\Pi$ 为凸集，$h$ 在 $\Pi$ 上为凸函数，$\pi_{\text{opt}} = \arg\min_{\pi\in\Pi} \big(h(\pi) + \alpha D(\pi\|\pi_{t-1})\big)$。则对任意 $\pi\in\Pi$：
$$
h(\pi_{\text{opt}}) + \alpha D(\pi_{\text{opt}}\|\pi_{t-1}) \le h(\pi) + \alpha D(\pi\|\pi_{t-1}) - \alpha D(\pi\|\pi_{\text{opt}})
$$

**简证**：由一阶最优性条件 $\nabla h(\pi_{\text{opt}}) + \alpha\nabla D(\pi_{\text{opt}}\|\pi_{t-1}) = 0$，结合 Bregman 散度的三点恒等式
$$
D(\pi\|\pi_{t-1}) - D(\pi_{\text{opt}}\|\pi_{t-1}) = D(\pi\|\pi_{\text{opt}}) + \langle \nabla D(\pi_{\text{opt}}\|\pi_{t-1}), \pi - \pi_{\text{opt}}\rangle
$$
及 $h$ 的凸性 $h(\pi) - h(\pi_{\text{opt}}) \ge \langle \nabla h(\pi_{\text{opt}}), \pi - \pi_{\text{opt}}\rangle$，代入整理即得。

**在本文中的用法**：令 $h(\pi) = \langle \pi_{t-1}-\pi, \hat f_t(x_t)\rangle + Q_t\langle \pi, \check g_t(x_t)\rangle$，此时最优解正是 $\pi_t$。取 $\pi = \pi^*$，并在不等式两边同时加上 $\langle \pi^* - \pi_{t-1}, f(x_t)\rangle$，就得到单步关键不等式 (8)：
$$
\begin{aligned}
\langle \pi^*-\pi_t, f(x_t)\rangle + Q_t\langle \pi_t, \check g_t(x_t)\rangle + \alpha D(\pi_t\|\pi_{t-1})
&\le \langle \pi^*-\pi_t, f(x_t)-\hat f_t(x_t)\rangle + Q_t\langle \pi^*, \check g_t(x_t)-g(x_t)\rangle \\
&\quad + Q_t\langle \pi^*, g(x_t)\rangle + \alpha D(\pi^*\|\pi_{t-1}) - \alpha D(\pi^*\|\pi_t)
\end{aligned}
$$
其中对 $x_t$ 取期望后，$\mathbb E_x[Q_t\langle \pi^*, g(x_t)\rangle] \le 0$（由 $\pi^*$ 的可行性）；右边的 KL 差可以直接望远镜求和；而左边多出来的 $+\alpha D(\pi_t\|\pi_{t-1})$ 后面正好拿来抵消 Lemma 5.7 的策略变化惩罚。

---

### Lemma 5.6：Drift Lemma（把 $\Delta_t$ 和 $Q_t\mathbb E_x[\langle \pi_t, \check g_t\rangle]$ 接上）

为什么 drift 会和 $Q_t \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]$ 联系在一起？

由 $q_t$ 的定义与 $Q_{t+1}$ 的更新规则，可以得到 $q_{t+1}$ 的等价更新式：
$$
q_{t+1} = \max\Big(-\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle],\; q_t + \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]\Big)
$$
为了绕开 $(\cdot)^+$ 截断带来的分情况讨论，作者引入增量函数 $\phi(\pi_t) := q_{t+1} - q_t$：
- 若未触发截断，则 $\phi(\pi_t) = \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]$；
- 若触发截断，则 $\phi(\pi_t) = -q_t - \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]$。

巧妙之处在于，**无论哪种情况**，恒有等式：
$$
q_t\big(\phi(\pi_t) - \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]\big) = -\big(\phi(\pi_t) + \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]\big)\big(\phi(\pi_t) - \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]\big)
$$
代入 $\Delta_t = \frac12\phi(\pi_t)^2 + q_t\phi(\pi_t)$ 化简后，平方项刚好凑出 $-\frac12\phi(\pi_t)^2 \le 0$，直接得到 **Lemma 5.6**：
$$
\begin{aligned}
\mathbb E_x[\Delta_t]
&\le q_t\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle] + \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]^2 \\
&= Q_t\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle] - \mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle] + \mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]^2
\end{aligned}
$$
把 $q_t = Q_t - \mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]$ 代回去后，$Q_t\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]$ 恰好与 Pushback 不等式 (8) 左边的同名项对接，只剩下一个麻烦的交叉项：
$$
-\mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]
$$

---

### Lemma 5.7：处理交叉项

这个交叉项是“两个不同时刻的期望的乘积”，很难直接求和。作者利用 $(a-b)^2$ 展开（配合 Hölder 不等式和 Jensen 不等式），把它下界成“两个平方的平均”减去“变化量惩罚”：
$$
\begin{aligned}
\mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]
&\ge \frac12\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]^2
+\frac12\mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]^2 \\
&\quad -\mathbb E_x[\|\check g_{t-1}(x)-\check g_t(x)\|_2^2]
-\|\pi_t-\pi_{t-1}\|_1^2
\end{aligned}
$$

**这一步堪称全篇最关键的代数魔法**：把它代回 Lemma 5.6 之后，原来的二次项 $+\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]^2$ 减去交叉项里的 $\frac12\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]^2 + \frac12\mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]^2$，**恰好变成了可望远镜相消的平方差**：
$$
+\frac12\Big(\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]^2 - \mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]^2\Big)
$$
而付出的代价只是额外出现两个“变化量”惩罚项：
- $\|\check g_{t-1}(x)-\check g_t(x)\|_2^2$：来自在线回归 oracle，整体变化量可控（在 5.2 里求和仅为 $\tilde O(1)$）；
- $\|\pi_t-\pi_{t-1}\|_1^2$：用 Pinsker 不等式转成 KL 散度，被 primal 正则抵消（下一条）。

---

### Lemma 5.9：Pinsker 不等式（为什么要求 $\alpha \ge 2$？）

Lemma 5.7 留下了 $\|\pi_t-\pi_{t-1}\|_1^2$，而 primal 更新里本来就有 KL 正则项带来的 $+\alpha D(\pi_t\|\pi_{t-1})$。Pinsker 不等式提供：
$$
\|\pi_t-\pi_{t-1}\|_1^2 \le 2D(\pi_t\|\pi_{t-1})
$$
因此只要步长/正则系数 $\alpha \ge 2$，就有 $\|\pi_t-\pi_{t-1}\|_1^2 - \alpha D(\pi_t\|\pi_{t-1}) \le 0$，把策略变化项彻底抵消掉，Lemma 5.3 由此干净闭合。

---

### 为什么要在对偶更新里用 $\mathbb E_x[\cdot]$（假设已知 context 分布）？

这是 Section 5.1 里一个非常关键、也最容易忽略的设计取舍（Remark 5.8）：

如果不知道上下文分布 $P(\cdot)$，只能用当前样本 $x_t$ 做更新：
$$
Q_{t+1} = \big(Q_t - \langle \pi_{t-1}, \check g_{t-1}(x_{t-1})\rangle + 2\langle \pi_t, \check g_t(x_t)\rangle\big)^+
$$
那么在 Lemma 5.7 中就会冒出 $\|\check g_{t-1}(x_{t-1})-\check g_t(x_t)\|_2^2$ 这样的项。它反映的不仅是估计器本身的变化，还夹杂了**不同上下文 $x_{t-1}$ 与 $x_t$ 之间的剧烈跳变**，求和后无法压成 $\tilde O(1)$。为了绕开这个分析障碍，作者采用“已知 $P(\cdot)$ 并在对偶更新中对 $x$ 取期望”的设定；论文也在 Section 4 补充说明，当分布未知时可以用经验分布替代，若上下文分布满足一定平滑性，理论分析不会退化。

---

## 2. Regret 分析（Section 5.2）

将 Lemma 5.3 对 $t=1,\dots,T$ 求和，左边直接变成总 Regret 加望远镜求和后的末项势能：
$$
\mathbb E\bigg[\sum_{t=1}^T \langle \pi^*-\pi_t, f(x_t)\rangle\bigg] + \frac12\mathbb E[q_{T+1}^2]
$$
右边 5 项逐一界定（这里正好用上前面 Assumption 3.2 的全部性质）：

1. **奖励估计误差项**（Cauchy-Schwarz + $(\#)$）：
$$
\mathbb E\bigg[2\sum_{t=1}^T \|f(x_t)-\hat f_t(x_t)\|\bigg] \le 2|\mathcal A|\sqrt{T\sum_{t=1}^T \|\varepsilon_t(x,a,p)\|_2^2} = \tilde O(\sqrt T)
$$
2. **成本估计误差乘队列项**（体现单边 LCB 与 $p=1/T^2$ 的巧妙配合）：
   按好事件 $\mathcal E$ 与坏事件 $\bar{\mathcal E}$ 拆开期望：
   - 在 $\mathcal E$ 上，由 LCB 单边性 $\check g_t(x_t) \le g(x_t)$ 且 $Q_t \ge 0,\ \pi^* \ge 0$，直接有 $Q_t\langle \pi^*, \check g_t(x_t)-g(x_t)\rangle \le 0$，**整项直接免费扔掉**；
   - 在 $\bar{\mathcal E}$ 上（概率仅 $p = 1/T^2$），由对偶更新规则知 $Q_t \le 2T$，从而
$$
\mathbb E\bigg[\sum_{t=1}^T Q_t\langle \pi^*, \check g_t(x_t)-g(x_t)\rangle\bigg] \le 4|\mathcal A|pT^2 = O(1)
$$
3. **KL 望远镜项**：
$$
\mathbb E\bigg[\sum_{t=1}^T \alpha\big(D(\pi^*\|\pi_{t-1})-D(\pi^*\|\pi_t)\big)\bigg] \le \alpha\mathbb E[D(\pi^*\|\pi_0)] \le \alpha\log|\mathcal A| = O(1)
$$
4. **成本估计相邻变化平方和**（用真实 $g$ 搭桥 + $(\#)$）：
$$
\mathbb E\bigg[\sum_{t=1}^T \|\check g_{t-1}(x)-\check g_t(x)\|^2\bigg] \lesssim \mathbb E\bigg[\sum_{t=1}^T \|\check g_t(x)-g(x)\|^2\bigg] = \tilde O(1)
$$
5. **平方期望望远镜项**：
$$
\sum_{t=1}^T \frac{\mathbb E[\langle\pi_t,\check g_t(x)\rangle]^2 - \mathbb E[\langle\pi_{t-1},\check g_{t-1}(x)\rangle]^2}{2} = \frac{\mathbb E[\langle\pi_T,\check g_T(x)\rangle]^2}{2} \le \frac12 = O(1)
$$

汇总 5 项，得到全篇最核心的**统一上界**：
$$
\mathcal R(T) + \frac12\mathbb E[q_{T+1}^2] \le \tilde O(\sqrt T) \tag{*}
$$
因为 $\frac12\mathbb E[q_{T+1}^2] \ge 0$，直接舍去即得最优 Regret：
$$
\mathcal R(T) = \tilde O(\sqrt T)
$$

---

## 3. Violation 分析与“摆脱 Slater 条件”的本质（Section 5.3）

### 第一步：用 $q_{T+1}$ 控住累计估计违约

由 $Q_{t+1}$ 的更新规则去掉 $(\cdot)^+$ 截断：
$$
Q_{t+1} \ge Q_t - \mathbb E_x[\langle\pi_{t-1},\check g_{t-1}(x)\rangle] + 2\mathbb E_x[\langle\pi_t,\check g_t(x)\rangle]
$$
对 $t=1,\dots,T$ 累加并取期望（利用 $Q_1=0$ 以及 $|\langle \pi_T,\check g_T\rangle|\le 1$）：
$$
\mathbb E\bigg[\sum_{t=1}^T \langle \pi_t, \check g_t(x)\rangle\bigg] \le \mathbb E[Q_{T+1}] + 1 \le \mathbb E[q_{T+1}] + 2
$$

### 第二步：直接从统一上界 $(*)$ 反解出 $q_{T+1} = O(\sqrt T)$

将 $(*)$ 移项，把 $\mathcal R(T)$ 挪到不等式右侧：
$$
\frac12\mathbb E[q_{T+1}^2] \le \tilde O(\sqrt T) + \mathbb E\bigg[\sum_{t=1}^T \langle \pi_t - \pi^*, f(x_t)\rangle\bigg] \le \tilde O(\sqrt T) + 2T = O(T)
$$
这里仅仅用到了“奖励有界 $f(x,a)\in[0,1]$”，因此负的 regret 最多也就是 $O(T)$！再由 Jensen 不等式立刻得：
$$
\mathbb E[q_{T+1}] \le \sqrt{\mathbb E[q_{T+1}^2]} = O(\sqrt T)
$$

### 第三步：还原真实的 Constraint Violation

把真实成本拆成“估计误差 + 估计违约”：
$$
\mathcal V(T) = \mathbb E\bigg[\sum_{t=1}^T \langle \pi_t, g(x)-\check g_t(x)\rangle\bigg] + \mathbb E\bigg[\sum_{t=1}^T \langle \pi_t, \check g_t(x)\rangle\bigg] \le \underbrace{\mathbb E\bigg[\sum_{t=1}^T \|g(x)-\check g_t(x)\|\bigg]}_{\tilde O(\sqrt T)} + \underbrace{\mathbb E[q_{T+1}]}_{O(\sqrt T)} + 2 = \tilde O(\sqrt T)
$$

> **回头看为什么这里根本不需要 Slater 条件？**
> - 传统 Drift-plus-Penalty（如 Guo & Liu, 2024）中，漂移展开的二次项是 $O(1)$ 每步、$T$ 步累加是 $O(T)$，为了不让 $O(T)$ 淹没 Regret，必须乘以权衡参数 $V$ 写成 $V\cdot \mathcal R(T) + \frac12\mathbb E[Q_{T+1}^2] \le O(T) + V\tilde O(\sqrt T)$。这导致：要么引入 Slater 负漂移 $-\delta Q_t$ 压住队列（带来 $1/\delta$ 甚至 $1/\delta^2$ 依赖），要么只能调 $V = T^{1/4}$ 折中出 $T^{3/4}$。
> - 本文通过乐观对偶更新 + $q_t$ 平移，把每步的二次项变成了**总和仅 $O(1)$ 的望远镜差分项**，从而**彻底省掉了权衡参数 $V$**（等价于 $V=1$ 无损成立）。于是 $(*)$ 里 Regret 与 $\frac12\mathbb E[q_{T+1}^2]$ 平权相加被 $\tilde O(\sqrt T)$ 控住——扔掉 $q_{T+1}^2$ 直接得 $\mathcal R(T)=\tilde O(\sqrt T)$，借奖励有界反解 $q_{T+1}^2 \le O(T)$ 直接开根号得 $q_{T+1}=O(\sqrt T)$，全程无需任何负漂移假设！

---

# 扩展应用

## 1. 背包约束下的上下文老虎机 CBwK（Section 6）

在经典 CBwK 中，$c_t(x_t,a_t) = w_t(x_t,a_t) - b$（$b=B/T$ 为轮均预算），且一旦累计消耗达到总预算 $B$ 交互就**硬停止（hard-stopping）**，此时违约恒为 $0$，提前停止的代价全部折算进 Regret。

定义停时 $\tau = \arg\min_{t\in[T]}\big\{t \mid \sum_{s=1}^t w_s(x_s,a_s) \ge B\big\}$，将总 Regret 拆分为“停止前”和“停止后”两部分：
$$
\mathcal R(T) = \underbrace{\mathbb E\bigg[\sum_{t=1}^\tau (\nu^* - r_t(x_t,a_t))\bigg]}_{\text{停止前 regret}} + \underbrace{\mathbb E[(T-\tau)\nu^*]}_{\text{停止后 regret}}
$$

- **停止前 Regret**：对前 $\tau$ 轮直接套用 Lemma 5.3 求和，得到 $\tilde O(\sqrt\tau) = \tilde O(\sqrt T)$；
- **停止后 Regret**：软约束下的违约界成了控制提前停止的代理。由停时定义与 $q_{\tau+1}$ 的性质有 $q_{\tau+1} + \tau b \ge B = Tb$，且对任意 $t\in[T]$ 均有 $\mathbb E[q_t] = \tilde O(\sqrt T)$，于是
$$
\mathbb E[(T-\tau)\nu^*] \le \frac{\nu^*}{b}\mathbb E[q_{\tau+1}] = \tilde O\bigg(\frac{\nu^*}{b}\sqrt T\bigg)
$$

合并即得 **Theorem 6.1**：
$$
\mathcal R(T) = \tilde O\bigg(\Big(1+\frac{\nu^*}{b}\Big)\sqrt T\bigg)
$$
**亮点**：该结论在**全预算区间 $B = \Omega(1)$** 下成立且不依赖 Slater 条件；而此前 Chzhen et al. (2024) 与 Guo & Liu (2025) 仅覆盖小预算区间 $B = \Omega(\sqrt T)$，且都依赖 Slater 条件。

---

## 2. 无上下文 MAB 的 Best-of-Both-Worlds（Section 7）

当去掉上下文、考虑**奖励任意对抗**，而**约束既可能是随机（i.i.d.）也可能是对抗**的经典 MAB 问题时，$\text{Optimistic}^3$ 的主体结构（KL 正则 OMD + 乐观对偶更新）**完全不用改**，只需替换第一步的“乐观估计器”：

- **对抗奖励估计器**：采用标准 EXP3 无偏估计 $\hat r_t(a) = \frac{r_t(a)}{\pi_t(a)}\mathbb I(a=a_t)$；
- **自适应成本 LCB 估计器**（借鉴 Bernasconi et al., 2024a）：$\check c_t(a) = \bar c_t(a) - b_t(a)$，其中 $b_t(a) = \sqrt{\frac{\gamma\log T}{n_t(a)}}$，而 $\bar c_t(a)$ 按在线梯度下降形式更新：
$$
\bar c_{t+1}(a) = \bar c_t(a) - \eta_t(a)\big(\bar c_t(a) - c_t(a)\big)\quad (\text{若 } a = a_t),\qquad \eta_\tau(a) = \frac{1+\Gamma_\tau}{n_{\tau,a}}
$$
  其中 $\Gamma_\tau = \big[\sum_{s=1}^\tau c_s(a_s) - \nu_{\max}\sqrt{KT}\big]_0^{\nu_{\max}\sqrt{KT}}$ 为截断后的累计违约。
  - **直觉**：当约束平稳、违约不大时 $\Gamma_\tau = 0$，此时 $\eta_\tau(a) = 1/n_{\tau,a}$，$\bar c_t(a)$ 退化为普通经验均值（适配随机约束）；一旦对抗环境导致违约激增，$\Gamma_\tau$ 抬高学习率 $\eta_\tau(a)$，让估计器更看重近期样本（快速追踪对抗变化）。

由此得到 **Theorem 7.1**（Best-of-Both-Worlds）：
- **随机约束（无需 Slater 条件）**：$\mathcal R(T) = \tilde O(\sqrt T)$，$\mathcal V(T) = \tilde O(\sqrt T)$；
- **对抗约束（需 Slater 常数 $\rho := -\inf_{a\in\mathcal A}\max_{t\in[T]} c_t(a)$）**：因对抗约束下无法实现亚线性绝对 regret，改用竞争比 $\beta = \frac{\rho}{1+\rho}$ 对齐无约束最优值 $\text{OPT}_{\text{adv}}$（分析中对比混合策略 $\pi_{\text{mix}} = \beta\pi^*_{\text{adv}} + (1-\beta)\pi_{\text{null}}$），取得 $\beta\text{-}\mathcal R(T) = \tilde O(\sqrt T)$ 与 $\mathcal V(T) = \tilde O(\sqrt T)$。

相比 Bernasconi et al. (2024a) 每轮都要基于估计成本构造安全可行集并求解线性规划（LP），$\text{Optimistic}^3$ 保持了梯度/闭式更新，计算开销显著更低。

---

# 小结

整篇论文的核心亮点在于**用极简的算法改动（对偶更新加一步乐观外推 + primal 用 KL 正则 OMD）解决了长期困扰带约束 contextual bandits 的 Slater 依赖问题**，证明结构大概是这样：

$$
\text{Pushback} + \text{Drift (平移 } q_t\text{)} + \text{交叉项拆平方差} + \text{Pinsker } (\alpha\ge 2) \;\Longrightarrow\; \mathcal R(T) + \frac12\mathbb E[q_{T+1}^2] \le \tilde O(\sqrt T)
$$

值得注意的几个理论局限：
1. **已知上下文分布 $P(\cdot)$**：这是对偶更新中使用 $\mathbb E_x[\cdot]$ 以消除上下文跳变项 $\|\check g_{t-1}(x_{t-1}) - \check g_t(x_t)\|^2$ 的前提；如何在不依赖 $P(\cdot)$ 先验或平滑性假设的情况下去掉这一限制，论文将其列为重要 future work。
2. **对抗约束证明的额外要求**：Appendix D.2 在用非递增学习率 $\eta_t(a)$ 放缩 $\sum \langle \pi_t, c_t - \bar c_t\rangle$ 时（Eq. 31），实际上需要成本（或估计成本 $\bar c_t(a)$）非负。
3. **单约束表述**：正文均以单约束推导，多约束时对偶变量变为向量 $Q_t \in \mathbb R_+^m$，各项界中会相应带上约束维度的依赖。

---
title: S10-Arboricity
date: 2026-12-20
tags: [graph theory]
categories: [Synapse]
math: true
---

More than an elegant combinatorial parameter, arboricity underpins triangle counting, dynamic graph maintenance, and complexity bounds in sparse graph algorithms.

<!--more-->

在衡量一个简单无向图 $G=(V, E)$ 的“稀疏程度”时，平均度数 $\frac{2m}{n}$ 往往是一个具有误导性的指标：只要往一个稠密团里塞入大量孤立点，整张图的平均度数就能被拉得很低。为了刻画图的**局部最大稠密度**（即最稠密子图的稀疏性），图论中引入了荫度（Arboricity）的概念。

## 1. 定义与基本性质

简单无向图 $G=(V, E)$ 的**荫度**，记作 $a(G)$，定义为**将 $G$ 的边集 $E$ 划分为若干个森林（Forest，即无环子图）所需的最小森林数量**（该定义也自然适用于无自环的多重图）。

直观来看：

- 若 $G$ 是至少含一条边的森林（或树），则 $a(G) = 1$（空边图则有 $a(G) = 0$）。
- 若 $G$ 是简单平面图，当 $\vert{}V(H)\vert{} \ge 3$ 时由欧拉公式推论有 $\vert{}E(H)\vert{} \le 3\vert{}V(H)\vert{} - 6$（而 $\vert{}V(H)\vert{} = 2$ 时显然有 $\vert{}E(H)\vert{} \le 1 \le 3(\vert{}V(H)\vert{} - 1)$），结合下文的 Nash-Williams 定理，可知 $a(G) \le 3$。
- 对于任意含 $m$ 条边的简单图，$a(G) = O(\sqrt{m})$。

### 与退化度（Degeneracy）的关系

另一个常与荫度同时出现的参数是图的**退化度（Degeneracy）**（Lick & White, 1970），记作 $d(G)$：它是最小的整数 $k$，使得 $G$ 的任意非空子图中都至少存在一个度数不超过 $k$ 的顶点。

当 $G$ 至少包含一条边（即 $a(G) \ge 1$）时，荫度与退化度在常数因子内等价，满足：

$$
a(G) \le d(G) \le 2a(G) - 1
$$

证明非常直接：

1. **左半部分（$a(G) \le d(G)$）**：反复删除当前图中度数最小的顶点，可以得到一个顶点序列（退化序）。将每条边从先删除的端点指向后删除的端点，每个顶点的出度不超过 $d(G)$。将每个顶点的出边分别染上 $1, 2, \dots, d(G)$ 中互不相同的颜色，于是每个颜色类中任意顶点的出度至多为 $1$。若同色边构成一个无向环，则该环中在退化序里最先出现的顶点在环内的两条边必均向外指出，与其出度至多为 $1$ 矛盾；因此每种颜色构成一个森林，故 $a(G) \le d(G)$。
2. **右半部分（$d(G) \le 2a(G) - 1$）**：若 $G$ 可被划分为 $a(G) \ge 1$ 个森林，则对任意非空子图 $H$，有 $\vert{}E(H)\vert{} \le a(G)(\vert{}V(H)\vert{} - 1) < a(G)\vert{}V(H)\vert{}$。因此 $H$ 的平均度数严格小于 $2a(G)$，必然存在度数 $\le 2a(G) - 1$ 的顶点。

这一不等式的工程意义在于：**计算精确的 $a(G)$ 需要网络流或拟阵并等超线性算法，但在大多数只需要 $O(a(G))$ 复杂度的算法中，直接用线性时间（Matula & Beck, 1983）求出退化度 $d(G)$ 作为 2-近似就完全足够了。**

## 2. 核心定理：Nash-Williams 定理

荫度的核心理论基石是 1964 年证明的 **Nash-Williams 定理**，它给出了荫度的精确极小-极大（min-max）刻画：

> **定理（Nash-Williams, 1964）**：对于任意至少包含一条边的无自环无向图 $G=(V, E)$，
>
> $$
> a(G) = \max_{H \subseteq G,\, \vert{}V(H)\vert{} \ge 2} \left\lceil \frac{\vert{}E(H)\vert{}}{\vert{}V(H)\vert{} - 1} \right\rceil
> $$

**必要性**是显然的：在任意子图 $H$ 中，每个森林至多包含 $\vert{}V(H)\vert{} - 1$ 条边，因此覆盖 $H$ 的所有边至少需要 $\lceil \frac{\vert{}E(H)\vert{}}{\vert{}V(H)\vert{} - 1} \rceil$ 个森林。

**充分性**是非平凡的，它在现代组合优化中通常被视为 **Edmonds (1965) 拟阵并/拟阵划分定理（Matroid Union / Partitioning Theorem）**的直接推论：图 $G$ 的边集上可以定义图拟阵（Graphic Matroid），其独立集恰好是森林。将边集划分为 $k$ 个森林，等价于判断 $E$ 是否属于 $k$ 个相同图拟阵的并；利用拟阵并的秩函数公式，即可导出上述条件（此外 Chen et al., 1994 也给出了仅两页的初等组合证明）。

利用 Nash-Williams 定理，我们可以立刻证明简单图满足 $a(G) = O(\sqrt{m})$：对任意子图 $H$（设 $n_H = \vert{}V(H)\vert{} \ge 2$），一方面 $\vert{}E(H)\vert{} \le \binom{n_H}{2}$，故 $\frac{\vert{}E(H)\vert{}}{n_H - 1} \le \frac{n_H}{2}$；另一方面 $\vert{}E(H)\vert{} \le m$，故 $\frac{\vert{}E(H)\vert{}}{n_H - 1} \le \frac{m}{n_H - 1}$。两者取最小值，显然不超过 $O(\sqrt{m})$。

## 3. 经典算法与应用

### 3.1 有界出度定向与三元环计数

在算法竞赛中，最经典的荫度应用莫过于 **Chiba-Nishizeki (1985) 算法**，它能在 $O(n + m \cdot a(G))$ 时间内枚举无向图中的所有三元环（Triangles）。

核心思想是给无向图定向，利用局部低出度（或小度优先）压缩搜索空间，常见有两种定向方式：

- **退化序定向（常数因子最优）**：使用线性时间（桶排序模拟剥离最小度点）求出退化序，边从先删的点指向后删的点，保证最大出度 $\Delta^+ \le d(G) \le 2a(G) - 1 = O(a(G))$。（注：理论上最小的最大出度是伪荫度 $p(G) = \max_{H \subseteq G,\, \vert{}V(H)\vert{} \ge 1} \lceil \frac{\vert{}E(H)\vert{}}{\vert{}V(H)\vert{}} \rceil \le a(G)$，退化序定向是其 2-近似。）
- **竞赛常用简化（度定向）**：直接将每条边从度数小的点指向度数大的点（度数相同按编号大小定向），代码只需三行。需要注意，**度定向并不保证 $\Delta^+ = O(a(G))$**，仅保证 $\Delta^+ \le \sqrt{2m} = O(\sqrt{m})$（反例：一棵树 $a(G)=1$，根连 $d$ 个儿子、每个儿子各挂 $d$ 个叶子，此时根的出度达 $d = \Theta(\sqrt{m})$）；但在三元环计数中，它依然能达到 $O(m \cdot a(G))$ 的总复杂度。

定向完成后，枚举三元环的流程如下：

1. 枚举每个顶点 $u$，将其所有出边邻居 $v \in N^+(u)$ 打上标记 `vis[v] = u`。
2. 再次枚举 $v \in N^+(u)$，并枚举 $v$ 的出边邻居 $w \in N^+(v)$。
3. 若 `vis[w] == u`，则 $(u, v, w)$ 构成一个三元环。

**复杂度分析**：

由于定向后是有向无环图（DAG），每个三元环恰好在**该三元环中**入度为 0 的那个顶点 $u$ 处被统计一次。内层循环的总执行次数为 $\sum_{(u \to v) \in E^+} \text{outdeg}(v)$：

- 若采用**退化序定向**，直接由最大出度上界可得：

$$
\sum_{(u \to v) \in E^+} \text{outdeg}(v) \le m \cdot \Delta^+ = O(m \cdot a(G))
$$

- 若采用**度定向**，虽然不能直接用 $m \cdot \Delta^+$ 放缩到 $O(m \cdot a(G))$，但利用每条边均由低度指向高度的性质及 Chiba & Nishizeki (1985) 引理，依然有：

$$
\sum_{(u \to v) \in E^+} \text{outdeg}(v) = \sum_{v \in V} \text{indeg}(v)\cdot \text{outdeg}(v) \le \sum_{v \in V} \deg(v)\cdot \text{outdeg}(v) = \sum_{(v, w) \in E} \min(\deg(v), \deg(w)) \le 2a(G)m
$$

计入外层遍历顶点与边的开销，总时间复杂度均为 $O(n + m \cdot a(G))$（无孤立点时即 $O(m \cdot a(G))$）。对于一般简单图，这直接给出了经典的 $O(m\sqrt{m})$ 三元环计数算法；对于平面图等有界荫度图，复杂度直接降至线性 $O(n + m)$。同样的定向思想也可推广到四元环（$C_4$）计数（$O(m \cdot a(G))$）以及 $k$-团（$K_k$）枚举（$O(k \cdot a(G)^{k-2} \cdot m)$）中（Chiba & Nishizeki, 1985）。

### 3.2 精确计算荫度：最大流与二分

如果需要精确求出 $a(G)$（而不仅仅是 2-近似），可以利用 Nash-Williams 定理将其转化为**判定是否存在子图 $H$ 满足 $\vert{}E(H)\vert{} > k(\vert{}V(H)\vert{} - 1)$**。

对 $k$ 进行二分查找。固定 $k$ 后，判定条件等价于：

$$
\max_{H \subseteq G,\, \vert{}V(H)\vert{} \ge 1} \big( \vert{}E(H)\vert{} - k\vert{}V(H)\vert{} \big) > -k
$$

这是一个标准的最大权闭合子图（Maximum Weight Closure）问题，也是最大密度子图（Densest Subgraph，Goldberg, 1984）的经典建模：

- 建立源点 $S$ 和汇点 $T$。
- 每条边 $e=(u,v) \in E$ 对应一个点，连边 $S \to e$，容量为 $1$；连边 $e \to u$ 和 $e \to v$，容量为 $\infty$。
- 每个顶点 $v \in V$ 连边 $v \to T$，容量为 $k$。

注意，直接求全局最小割可能会选出空集 $H = \emptyset$（此时 $\vert{}E(H)\vert{} - k\vert{}V(H)\vert{} = 0 > -k$ 恒成立）。因此常见做法（Picard & Queyranne, 1982）是枚举一个顶点 $r \in V$：将 $r \to T$ 的容量设为 $0$（等价于免除选入 $r$ 的代价 $k$，目标式转为判定 $\vert{}E(H)\vert{} - k(\vert{}V(H)\vert{} - 1) > 0$，此时只需判断最小割是否严格小于 $\vert{}E\vert{}$；亦可保留 $r \to T$ 容量为 $k$ 并新增 $S \to r$ 容量 $\infty$ 以强制选入 $r$，判断最小割是否小于 $\vert{}E\vert{} + k$）。若要避免枚举 $r$，可改用基于**拟阵并（Matroid Union / Sum）**的增量算法，如 Gabow & Westermann (1992) 给出的 $O(a(G)n\sqrt{m} + a(G)n\log n)$ 算法。

### 3.3 动态图中的荫度维护

在理论计算机科学（TCS）的动态图领域，荫度同样是核心参数。例如 **Brodal & Fagerberg (1999)** 证明了：对于荫度始终不超过 $\alpha$ 的动态图（从空图出发，支持加边、删边与邻接查询），若使用无序邻接表并取最大出度上界 $\Delta = 4\alpha$，可以在**线性空间 $O(n + m)$** 内动态维护一个 $O(\alpha)$-定向，支持：

- `Insert(u, v)`：均摊 $O(1)$ 时间；
- `Delete(u, v)`：均摊 $O(\alpha + \log n)$ 时间；
- `Adjacent(u, v)`：**最坏 $O(\alpha)$** 时间（判断两点是否相邻只需扫描两端点各自的出边表）。

若将出边表换为平衡搜索树，则查询为最坏 $O(\log \alpha)$、加边为均摊 $O(\log \alpha)$、删边为均摊 $O(\log n)$。值得一提的是，该论文还证明了一个匹配下界：如果强行要求每个顶点的出度严格不超过 $\alpha$，则任何动态算法均摊每次更新都可能被迫反转 $\Omega(n / \alpha^2)$ 条边——这也说明了放宽出度至 $O(\alpha)$ 的必要性。

这一动态定向框架及其后续改进（如 He, Tang & Zeh, 2014）为大量有界荫度动态图算法奠定了基础：例如动态维护**极大匹配（Maximal Matching）**或 **$(1+\varepsilon)$-近似最大匹配**（Neiman & Solomon, 2013；Peleg & Solomon, 2016），以及动态顶点着色（如显式 $O(\alpha \log n)$-着色或隐式 $2^{O(\alpha)}$-着色，见 Solomon & Wein, 2018；Henzinger, Neumann & Wiese, 2020），得以在稀疏动态图中突破一般图的更新时间瓶颈。

荫度之所以在组合数学与算法设计中同时占据重要地位，是因为它精准地连接了**结构极值**（最稠密子图）与**算法复杂度**（定向后的局部搜索空间）。在面对稀疏图问题时，将分析视角从全局边数 $m$ 切换到荫度 $a(G)$，往往能看到算法真正的性能边界。

## References

- **Brodal, G. S., & Fagerberg, R. (1999).** Dynamic representations of sparse graphs. In *Proceedings of the 6th International Workshop on Algorithms and Data Structures (WADS 1999)*, LNCS 1663, pp. 342–351.
- **Chen, B., Matsumoto, M., Wang, J., Zhang, Z., & Zhang, J. (1994).** A short proof of Nash-Williams' theorem for the arboricity of a graph. *Graphs and Combinatorics*, 10(1), 27–28.
- **Chiba, N., & Nishizeki, T. (1985).** Arboricity and subgraph listing algorithms. *SIAM Journal on Computing*, 14(1), 210–223.
- **Edmonds, J. (1965).** Minimum partition of a matroid into independent subsets. *Journal of Research of the National Bureau of Standards, Section B*, 69B, 67–72.
- **Gabow, H. N., & Westermann, H. H. (1992).** Forests, frames, and games: Algorithms for matroid sums and applications. *Algorithmica*, 7, 465–497.
- **Goldberg, A. V. (1984).** Finding a maximum density subgraph. Technical Report UCB/CSD-84-171, University of California, Berkeley.
- **He, M., Tang, G., & Zeh, N. (2014).** Orienting dynamic graphs, with applications to maximal matchings and adjacency queries. In *Proceedings of ISAAC 2014*.
- **Henzinger, M., Neumann, S., & Wiese, A. (2020).** Explicit and implicit dynamic coloring of graphs with bounded arboricity. *arXiv:2002.10142*.
- **Lick, D. R., & White, A. T. (1970).** $k$-degenerate graphs. *Canadian Journal of Mathematics*, 22(5), 1082–1096.
- **Matula, D. W., & Beck, L. L. (1983).** Smallest-last ordering and clustering and graph coloring algorithms. *Journal of the ACM*, 30(3), 417–427.
- **Nash-Williams, C. St. J. A. (1964).** Decomposition of finite graphs into forests. *Journal of the London Mathematical Society*, s1-39(1), 12.
- **Neiman, O., & Solomon, S. (2013).** Simple deterministic algorithms for fully dynamic maximal matching. In *Proceedings of STOC 2013*, pp. 745–754.
- **Peleg, D., & Solomon, S. (2016).** Dynamic $(1+\varepsilon)$-approximate matchings: A density-sensitive approach. In *Proceedings of SODA 2016*.
- **Picard, J.-C., & Queyranne, M. (1982).** A network flow solution to some nonlinear 0–1 programming problems, with applications to graph theory. *Networks*, 12, 141–160.
- **Solomon, S., & Wein, N. (2018).** Improved dynamic graph coloring. In *Proceedings of ESA 2018*, LIPIcs 112.



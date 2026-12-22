---
title: Kuhn-Munkres Algorithm
date: 2022-07-22
tag: [algorithm]
category: [Algorithms]
math: true
---

二分图匹配问题与 KM 算法

<!--more-->

二分图匹配的概念很容易理解：假设现在有一个二分图 $G=(V,E)$，对于它的一个子图 $M=(V_M,E_M)$，如果边集 $E_M$ 的所有边均没有共同的顶点，$M$ 就是 $G$ 的一个匹配。

对于一个匹配 $M$，其边数 $|E_M|$ 就是匹配数。二分图的最大匹配问题就是让你找出一个匹配数最大的匹配。

## 增广路

在找最大匹配之前，先尝试解决一个简单的问题：如果当前找到的匹配有优化的空间（存在更大的匹配），如何优化当前解？

如果这个问题可以比较简便的解决，那么就能够一步步得到最大匹配了。

我们定义**交错路径**为这样的一种路径：从一个未匹配点出发，交替经过非匹配边与匹配边形成的路径。

定义**增广路**为终点也是未匹配点的**交错路径**。

容易发现，只要把增广路里的匹配边变成非匹配边，非匹配边变成匹配边，那么就增加了一个匹配。这就是增广的过程。

**Berge's lemma**：匹配 $M$ 为图 $G=(V, E)$ 的最大匹配当且仅当 $G$ 中不存在 $M$-增广路。

必要性是显而易见的，用反证法很容易证明。

不太严谨地证明一下充分性：反证法，若不存在增广路且有一个更大的匹配 $M_1$，那么取两个匹配的边集的对称差，里面就是一些链和偶数长度的环。显然位于 $M_1$ 中的点的数量更多，所以可以找到一个从 $M_1$ 中的点出发的交错路，这就是增广路了。

## Hungarian Algorithm

有了增广路定理的基础后，匈牙利算法的原理就更容易理解了。逐一枚举二分图左部的顶点，每次寻找一条增广路，只要找到增广路就进行增广，并更新匹配结果；否则意味着能与这个点匹配的右部的点已经被耗尽了，之前占用这些右部的点的左部的点也转不到别的地方去，所以这个点已经彻底没用了，直接枚举下一个即可。

参考代码以[UOJ#78. 二分图最大匹配](https://uoj.ac/problem/78)为例：

``` cpp
#include <bits/stdc++.h>
using namespace std;
const int maxn = 500 + 5;
vector<int> g[maxn];
int matchL[maxn], matchR[maxn], vis[maxn];
int L, R, k;
bool augment(int u) {
    for (auto &v : g[u]) {
        if (vis[v])
            continue;
        vis[v] = true;
        if (!matchR[v] || augment(matchR[v])) {
            matchR[v] = u;
            matchL[u] = v;
            return true;
        }
    }
    return false;
}
int Hungarian() {
    int cnt = 0;
    for (int u = 1; u <= L; ++u) {
        memset(vis, 0, sizeof(vis));
        if (augment(u))
            ++cnt;
    }
    return cnt;
}
int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    cin >> L >> R >> k;
    for (int i = 1, u, v; i <= k; ++i) {
        cin >> u >> v;
        g[u].push_back(v);
    }
    cout << Hungarian() << endl;
    for (int i = 1; i <= L; ++i) {
        cout << matchL[i] << " ";
    }
    return 0;
}
```

显而易见，匈牙利算法的时间复杂度是 $O(|V||E|)$。

## Hopcroft–Karp Algorithm

二分图的最大匹配问题容易转化为最大流问题，所以也可以用网络流算法解决。由于二分图的特殊性，用 Dinic 算法求最大匹配的时间复杂度仅为 $O(\sqrt{|V|}|E|)$。Dinic 算法的一大特点是多路增广，其实匈牙利算法也可以用多路增广优化到同样的复杂度，这就是 Hopcroft–Karp 算法。

匈牙利算法的瓶颈在于每次只寻找一条增广路，找到后就重新开始下一轮搜索。Hopcroft–Karp 算法的改进思路是：**每一轮同时寻找一个极大点不相交的最短增广路集合**，并一次性沿这些路径全部增广。

具体来说，算法反复执行以下两个阶段，直到找不到增广路为止：

1. **BFS 分层**：将所有未匹配的左部点作为起点（距离设为 $0$）同时入队，沿着“非匹配边 $\to$ 匹配边”交替扩展，计算每个左部点到起点的最短距离 `dist[u]`，同时记录到达任意未匹配右部点的最短距离（即当前最短增广路的长度）。如果无法到达任何未匹配右部点，说明不存在增广路，算法结束。
2. **DFS 多路增广**：在 BFS 建立的分层图上（只走满足 `dist` 严格递增 $1$ 的边），依次从未匹配的左部点出发进行 DFS。如果从某个左部点出发找不到增广路，就将其 `dist` 置为 $\infty$（类似 Dinic 的剪枝），保证本轮中每个点、每条边至多只会被遍历常数次。这样就能在 $O(|V| + |E|)$ 的时间内找出一个极大的点不相交最短增广路集并完成增广。

核心实现如下（沿用上文变量定义，用虚拟点 `0` 统一代表未匹配的右部终点，因此 `dist[0]` 即为本轮最短增广路经过的左部点数）：

``` cpp
const int INF = 1e9;
int dist[maxn];

bool bfs() {
    queue<int> q;
    for (int u = 1; u <= L; ++u) {
        if (!matchL[u]) {
            dist[u] = 0;
            q.push(u);
        } else {
            dist[u] = INF;
        }
    }
    dist[0] = INF;
    while (!q.empty()) {
        int u = q.front();
        q.pop();
        if (dist[u] < dist[0]) {
            for (int v : g[u]) {
                if (dist[matchR[v]] == INF) {
                    dist[matchR[v]] = dist[u] + 1;
                    if (matchR[v])
                        q.push(matchR[v]);
                }
            }
        }
    }
    return dist[0] != INF;
}

bool dfs(int u) {
    if (u == 0)
        return true;
    for (int v : g[u]) {
        if (dist[matchR[v]] == dist[u] + 1 && dfs(matchR[v])) {
            matchR[v] = u;
            matchL[u] = v;
            return true;
        }
    }
    dist[u] = INF;
    return false;
}

int HopcroftKarp() {
    int cnt = 0;
    while (bfs()) {
        for (int u = 1; u <= L; ++u) {
            if (!matchL[u] && dfs(u))
                ++cnt;
        }
    }
    return cnt;
}
```

### 复杂度分析

每一轮 BFS 和 DFS 的总时间复杂度均为 $O(|V| + |E|)$，关键在于证明总轮数不超过 $O(\sqrt{|V|})$。

**引理**：设某轮增广前当前匹配为 $M$，最短 $M$-增广路的长度（边数）为 $d$；沿极大点不相交最短增广路集 $\mathcal{P} = \{P_1, \dots, P_k\}$ 增广得到新匹配 $M'$ 后，任意 $M'$-增广路 $P$ 的长度严格大于 $d$。

证明如下：

- 若 $P$ 与 $\mathcal{P}$ 中所有路径都点不相交，那么 $P$ 本身就是一条 $M$-增广路。由 $d$ 的最小性有 $|P| \ge d$；又由 $\mathcal{P}$ 的极大性，不可能有 $|P| = d$，故 $|P| > d$。
- 若 $P$ 与 $\mathcal{P}$ 中至少一条路径有公共顶点 $v$：由于增广后 $\mathcal{P}$ 上的每个顶点都已成为 $M'$-匹配点，且其对应的 $M'$-匹配边就在 $\mathcal{P}$ 内，而 $P$ 作为 $M'$-增广路不能以匹配点 $v$ 为端点，因此 $P$ 必然经过 $v$ 所在的这条 $M'$-匹配边。也就是说，$P$ 与 $P_1 \cup \dots \cup P_k$ 至少共享一条边。
  此时考虑新匹配 $M'' = M' \oplus P$，显然 $|M''| = |M'| + 1 = |M| + k + 1$。与 Berge's lemma 的证明类似，对称差 $M \oplus M''$ 中至少包含 $k + 1$ 条点不相交的 $M$-增广路，每条长度均不小于 $d$，故边数满足 $|M \oplus M''| \ge (k + 1)d$。另一方面，

  $$
  |M \oplus M''| = |(M \oplus M') \oplus P| = \sum_{i=1}^{k} |P_i| + |P| - 2|(P_1 \cup \dots \cup P_k) \cap P| \le kd + |P| - 2
  $$

  两式联立即得 $|P| \ge d + 2 > d$。

有了这条引理，总轮数的上界就呼之欲出了：

每进行一轮增广，最短增广路的长度至少增加 $2$。因此跑完 $\lfloor \sqrt{|V|} \rfloor$ 轮后，剩余的最短增广路长度至少为 $\sqrt{|V|}$。设此时匹配为 $M$，最大匹配为 $M^*$，那么对称差 $M \oplus M^*$ 中包含至少 $|M^*| - |M|$ 条点不相交的 $M$-增广路，每条路径至少包含 $\sqrt{|V|} + 1$ 个顶点。由于图的总点数只有 $|V|$，所以

$$
|M^*| - |M| \le \frac{|V|}{\sqrt{|V|} + 1} < \sqrt{|V|}
$$

之后每一轮至少会使匹配数增加 $1$，因此最多再跑 $\sqrt{|V|}$ 轮就会结束。总轮数为 $O(\sqrt{|V|})$，整体时间复杂度为 $O(\sqrt{|V|}|E|)$。

## Kuhn–Munkres Algorithm

前面讨论的都是无权二分图的最大匹配问题。如果给二分图的每条边加上权值 $w(u, v)$，希望找出权值和最大的匹配，这就是**二分图最大权匹配**问题。Kuhn–Munkres（KM）算法正是用来解决**二分图最大权完美匹配**的经典算法。

先假设二分图左右两部点数相等，均为 $n$，且构成完全二分图（求最大权完美匹配）。对于一般二分图的最大权匹配问题（左右点数不等、图不完全或不强制选满），只需令 $n = \max(L, R)$ 补足虚点，并将不存在的边以及不希望选入的负权边权值设为 $0$，最后把匹配中的零权边去掉即可统一转化。

### 可行顶标与相等子图

KM 算法的核心思想是引入**顶标（Labeling）**，把带权问题转化为无权子图上的匹配问题。

给每个左部点 $u$ 赋予顶标 $l_x(u)$，每个右部点 $v$ 赋予顶标 $l_y(v)$。如果对所有边 $(u, v)$ 都满足

$$
l_x(u) + l_y(v) \ge w(u, v)
$$

则称 $(l_x, l_y)$ 是一组**可行顶标**。进一步，将图中所有顶点以及仅满足 $l_x(u) + l_y(v) = w(u, v)$ 的边构成的子图称为**相等子图** $G_l$。

**定理**：若可行顶标 $(l_x, l_y)$ 对应的相等子图 $G_l$ 中存在完美匹配 $M^*$，则 $M^*$ 必为原图的最大权完美匹配。

证明非常直接：对原图的任意一个完美匹配 $M$，由于每个点恰好被覆盖一次，有

$$
\sum_{(u,v)\in M} w(u, v) \le \sum_{(u,v)\in M} \bigl(l_x(u) + l_y(v)\bigr) = \sum_{u=1}^{n} l_x(u) + \sum_{v=1}^{n} l_y(v) = \sum_{(u,v)\in M^*} \bigl(l_x(u) + l_y(v)\bigr) = \sum_{(u,v)\in M^*} w(u, v)
$$

> 从线性规划的角度看，最大权完美匹配对应的约束矩阵是全幺模的，因此可以直接松弛为线性规划来分析：可行顶标 $(l_x, l_y)$ 正是其对偶问题的可行解，而“只使用相等子图中的边进行匹配”恰好对应着**互补松弛条件**——一旦相等子图中出现完美匹配，原问题与对偶问题便同时达到最优。

### 顶标调整

有了上述定理，算法的整体思路就很清晰了：先构造一组初始可行顶标，如

$$
l_x(u) = \max_{1 \le v \le n} w(u, v), \qquad l_y(v) = 0
$$

随后像匈牙利算法一样，逐个枚举左部点 $u$，尝试在当前的相等子图 $G_l$ 中寻找增广路。

如果在当前的 $G_l$ 中找不到增广路，说明从 $u$ 出发搜索出的交错树已经走到了尽头。记这棵交错树访问到的左部点集合为 $S$，右部点集合为 $T$。此时：

- $T$ 中的所有点都已匹配，且它们的匹配对象全都在 $S$ 中；
- $S$ 与 $\bar{T} = R \setminus T$ 之间没有任何边在相等子图 $G_l$ 中。

为了让至少一条连接 $S$ 与 $\bar{T}$ 的新边进入相等子图，同时不破坏顶标的可行性和交错树内已有的边，我们计算最小松弛量：

$$
\delta = \min_{u' \in S,\; v' \notin T} \bigl(l_x(u') + l_y(v') - w(u', v')\bigr)
$$

并将顶标更新为：

$$
l_x(u') \leftarrow l_x(u') - \delta \quad (u' \in S), \qquad l_y(v') \leftarrow l_y(v') + \delta \quad (v' \in T)
$$

检查四类边的变化即可确认调整的合法性：

- $u' \in S, v' \in T$：$l_x(u') + l_y(v')$ 不变，交错树内原有的相等边和匹配边全部保留；
- $u' \in S, v' \notin T$：$l_x(u') + l_y(v')$ 减小 $\delta$，由 $\delta$ 的定义仍满足可行性，且至少有一条边变为相等边进入 $G_l$；
- $u' \notin S, v' \in T$：$l_x(u') + l_y(v')$ 增大 $\delta$，仍满足可行性（且 $T$ 中的点都与 $S$ 匹配，不会影响当前已匹配边）；
- $u' \notin S, v' \notin T$：顶标不变。

每次调整后，至少有一个新点 $v' \notin T$ 通过新加入的相等边变得可达：若 $v'$ 未匹配，则直接找到增广路；若 $v'$ 已匹配，则可将 $v'$ 加入 $T$、将其匹配点加入 $S$ 继续扩展。因此对单个左部点，至多调整 $n$ 次顶标就一定能找到增广路。

### 优化到 $O(n^3)$

如果每次修改顶标时都暴力 $O(n^2)$ 计算 $\delta$，并且修改后直接丢弃当前交错树、重新跑一遍 DFS，那么单次增广最坏需要 $O(n^3)$，总复杂度会退化为 $O(n^4)$。

一个常见的误区是：只引入松弛数组 `slack[v]`，对每个未访问的右部点维护

$$
\text{slack}[v] = \min_{u' \in S} \bigl(l_x(u') + l_y(v) - w(u', v)\bigr)
$$

使每次求 $\delta$ 降到 $O(n)$，但修改顶标后依然从头重跑 DFS——这种写法在刻意构造的数据下最坏仍然是 $O(n^4)$。

想要得到**真正稳定的 $O(n^3)$**，核心在于**保留已经建立的交错树（BFS / 迭代式扩展）**：

- 当某个新的左部点 $x$ 加入 $S$ 时，用 $x$ 去松弛所有 $v \notin T$ 的 `slack[v]`，并记录每个右部点 $v$ 是由交错树中哪一个右部点扩展而来的（记为 `pre[v]`）；
- 每次从所有未访问的右部点中选出 `slack` 最小的点 `nextY`，记其值为 $\delta$：
  - 若 $\delta = 0$，说明相等子图中本就存在一条连向 `nextY` 的边，直接扩展即可；
  - 若 $\delta > 0$，先按 $\delta$ 更新 $S, T$ 的顶标，并将所有未访问右部点的 `slack` 减去 $\delta$，此时 `nextY` 便进入相等子图；
- 如果 `nextY` 未匹配，沿 `pre` 一路倒推即可完成增广；否则将 `nextY` 加入 $T$，将其匹配点 `matchR[nextY]` 加入 $S$ 并继续下一轮松弛。

这样，在为单个左部点找增广路的过程中，每个右部点最多只会被加入 $T$ 一次，每次更新 `slack` 和顶标都是 $O(n)$，单次增广严格 $O(n^2)$，总时间复杂度为 $O(n^3)$。

核心代码实现如下（同样借用虚拟右部点 `0` 临时与当前左部点 `start` 配对，以统一 `lx[start]` 的更新和增广路的回溯）：

``` cpp
const long long INF = 1e18;
long long w[maxn][maxn], lx[maxn], ly[maxn], slack[maxn];
int matchR[maxn], pre[maxn];
bool visR[maxn];
int n;

void augment(int start) {
    fill(slack + 1, slack + n + 1, INF);
    fill(visR, visR + n + 1, false);
    fill(pre + 1, pre + n + 1, 0);

    int y = 0;
    matchR[0] = start;
    do {
        visR[y] = true;
        int x = matchR[y], nextY = 0;
        long long delta = INF;
        for (int v = 1; v <= n; ++v) {
            if (visR[v])
                continue;
            long long gap = lx[x] + ly[v] - w[x][v];
            if (gap < slack[v]) {
                slack[v] = gap;
                pre[v] = y;
            }
            if (slack[v] < delta) {
                delta = slack[v];
                nextY = v;
            }
        }
        for (int v = 0; v <= n; ++v) {
            if (visR[v]) {
                lx[matchR[v]] -= delta;
                ly[v] += delta;
            } else {
                slack[v] -= delta;
            }
        }
        y = nextY;
    } while (matchR[y] != 0);

    while (y != 0) {
        matchR[y] = matchR[pre[y]];
        y = pre[y];
    }
}

long long KM() {
    fill(matchR, matchR + n + 1, 0);
    fill(ly, ly + n + 1, 0);
    for (int u = 1; u <= n; ++u) {
        lx[u] = -INF;
        for (int v = 1; v <= n; ++v)
            lx[u] = max(lx[u], w[u][v]);
    }
    for (int u = 1; u <= n; ++u)
        augment(u);

    long long ans = 0;
    for (int v = 1; v <= n; ++v)
        ans += w[matchR[v]][v];
    return ans;
}
```

对于一般二分图最大权匹配的模板题（如 [UOJ#80. 二分图最大权匹配](https://uoj.ac/problem/80)），只需按前文的方法补点并将无边处权值初始化为 $0$，运行 `KM()` 后按 `w[matchR[v]][v] > 0` 还原每个点的实际匹配即可。


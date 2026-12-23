---
title: "CP-KV Sharding: Breaking the KV Capacity Wall in Context Parallelism for Long-Context LLM Serving"
date: 2026-12-23
tags: [infra]
categories: [Literature Review]
math: true
---

面向 MoE + MLA + DSA + MTP 长上下文（128K–1M）推理的 Prefill 侧 KV Cache 分片架构。核心思路是**页正交分片**：保持上层逻辑页号、Radix 前缀树与全局层索引完全不变，底层用免共识的 $B=16$ 块条带映射统一切分三类持久化状态，读路径靠“规整化零重排 + 双流层前预取”在节点内 NVLink 上掩盖通信。

<!--more-->

## 1. 背景：为什么原生 CP 会撞上容量墙

在现代长上下文 PD 分离（Prefill–Decode Disaggregation）架构中，Prefill 侧基本锁死 **TP + CP**：
- **纯 TP 不行**：DSA Indexer 的 $O(S^2)$ 全序列相关性打分无法按 head 切分，每张 TP 卡都会重复算一遍；同时稀疏 MLA kernel 往往需要 128-head 对齐 padding，TP 切得越细，Tensor Core 利用率掉得越厉害。
- **DP Attention 不行**：Agent / 多轮对话请求到达稀疏，单请求在 DP 下只跑在一张卡上，其余卡空转（128K 单请求 TTFT 比 CP 慢 6.74×）；且单卡私有 KV 池无法跨卡拼出一个 1M 上下文。
- **CP 的算力红利**：按 query token 切分后，64K 下 `fp8_mqa_logits` 加速 9.01×、稀疏 FlashMLA 加速 8.73×，128K 端到端 Prefill 提速 2.26×。

但原生 CP（Native CP）要求每张卡都能看到完整历史 KV，采用**全量复制**存储，直接引发**三层级联冗余**（注：论文里的 L1/L2 指 Serving 存储层级的 GPU HBM / Host DRAM，非 SM 内的 cache）：
1. **L1 GPU HBM 缩水 $N_{\text{cp}}\times$**：以 GLM-5.3 FP8 为例（78 层 576B MLA latent + 21 层 132B DSA `index_k`，纯负载 47.7 KB/token，含量化 scale/padding/元数据约 50.3–51.4 KB/token），8 卡节点在 CP=8 下逻辑容量仅 338.7K tokens，连单个 1M 请求都放不下。
2. **L2 Host HiCache 膨胀 $N_{\text{cp}}\times$**：每张卡各自把相同的前缀换出到主机内存，白白浪费 $N_{\text{cp}}\times$ DRAM 与 PCIe 带宽。
3. **P→D 传输瓶颈**：默认由 Rank 0 统一发送（50.3 KB/token），形成单卡出口拥塞。

> **容易踩的坑**：MoE+DSA 模型如果只切分 MLA KV 而保留 `index_k` 复制，CP=8 时等效单 token 体积会膨胀 $(47700 + 7 \times 21 \times 132)/47700 \approx 1.41\times$，直接吃掉约 **29%** 的理论扩容上限（最多只能扩到 5.69×）。

**为什么不用 SGLang 官方的 `LAYER-SPLIT`？**

`LAYER-SPLIT` 按 Transformer 层段切分 KV，虽能恢复 HBM 容量，但有两个硬伤：

- **全池广播开销 $O(C_{\text{L1}})$**：每层执行前，持有该层的 rank 会把**整个已分配的 KV 池**广播给其他卡，与当前请求长度无关，哪怕 100% Cold Miss 也要播，严重拖累长上下文和冷启动 TTFT。
- **层索引耦合**：每张卡只存 $\lceil L/N_{\text{cp}} \rceil$ 层，不仅原生拒绝 Pipeline Parallelism（PP），在同时开启 Host HiCache + MTP 投机解码时，MTP 草稿层带着全局层号 `layer_id = L` 去索引压缩后的主机层表，还会直接触发 `IndexError`。

## 2. 核心设计拆解

### 2.1 免共识块条带映射（$B=16$）：为什么可以不要目录？

传统分布式 KV 缓存（如 Mooncake / LMCache）需要维护动态目录（`logical_slot -> (node, physical_addr)`），目的是应对异步节点、异构显存与动态迁移，代价是每次分配/淘汰都要走 RPC、加锁或元数据同步。

CP-KV Sharding 抓住了一个关键不变量：**CP 组内是同构且确定性同步调度的，所有 rank 上的逻辑页号 $g$ 和 Radix 前缀树本身就完全镜像一致**。既然“哪个 token 在哪个逻辑槽位 $g$”已经达成共识，底层就不需要再建第二层物理目录，直接降维成类似 RAID-0 的纯算术映射：

$$
\text{owner}(g) = \left\lfloor \frac{g}{B} \right\rfloor \bmod N_{\text{cp}}, \quad \text{local}(g) = \left\lfloor \frac{g}{B \cdot N_{\text{cp}}} \right\rfloor \cdot B + (g \bmod B)
$$

- **零通信、零锁、统一管三类状态**：每张卡本地做一次整数除模就能 $O(1)$ 确定归属和物理行号，同一套映射同时接管 MLA latent KV、DSA `index_k` 和 MTP 草稿层，上层逻辑页表与全局层号 `0...L` 完全不动。
- **哨兵行保护**：每张卡保留本地物理 `row 0` 作为安全 padding 槽（实现中每卡预留 $2B=32$ 行做对齐与哨兵），保证合法槽位永远映射到非零行。
- **为什么取 $B=16$**：相比 $B=1$（token 级交错），$B=16$ 对齐了 GPU 向量化合并访存、PCIe DMA 突发和 RDMA 传输粒度，同时在请求长度 $> B \cdot N_{\text{cp}} = 128$ 时保持负载均衡。消融实验呈 U 型最优（128K L1 TTFT 相对 $B=1$：$B=8$ 降 12.1%，$B=16$ 降 **22.0%**，$B=32$ 反升至 -17.7%）。

### 2.2 读路径：规整化零重排 + 双流层前预取 + 动态 Scratch

当请求命中长度为 $S_{\text{hit}}$ 的前缀时，每张卡本地只有 $1/N_{\text{cp}}$ 的历史 KV，但 Indexer 和 Sparse MLA 需要完整历史视图。读路径靠三个机制把开销压到最低：

1. **按需拼装 + 零重排（Zero-Permute Assembly）**
   - 仅提取当前活跃前缀 $\mathcal{G}$ 中属于本卡的局部索引 $\mathcal{L}_r$，用安全哨兵 `row 0` 将各卡长度 pad 到统一值 $n_{\text{pad}} = \lceil \max_j |\mathcal{L}_j| / B \rceil \cdot B$，然后执行单次规整的 NCCL `AllGather`（连续序列下各卡偏差 $\le B$，128K 下总 padding 率 < 0.1%）。
   - **关键优化**：`AllGather` 之后**不把张量 permute 回时间顺序**（否则每层都要多一次全量 KV 的 HBM 读+写），而是直接保持 rank-regularized 布局留在临时缓冲 `_slots[b]` 中，尾部追加当前 chunk 新算的 $S_{\text{new}}$ tokens。每次前向只构造一张轻量级整型页表重映射 $\mathcal{R}$，Indexer 和 FlashMLA kernel 直接通过 $\mathcal{R}$ 间接索引 `_slots[b]`，实现零后置数据搬运。
2. **双流层前预取（Dual-Stream Layer-Ahead Prefetch）**
   - 独立通信流 `kv_gather_stream` 搭配乒乓双缓冲 `_slots[0/1]`：`compute_stream` 算第 $\ell$ 层的 DSA Indexer + Sparse MLA + MoE FFN 时，`kv_gather_stream` 异步执行第 $\ell+1$ 层的 `index_select`（< 1% 层计算时间）+ `AllGather`（约 10%–18% 层计算时间），通过 CUDA event 同步。
   - 在 ≤128K 节点内 NVLink 上，单层计算时间是通信时间的 5.5 倍以上，实测 `wait_event` stall **< 0.5%**。
3. **按需动态 Scratch**
   - 乒乓缓冲 `_slots[0/1]`（加上发送缓冲，总大小 $(2 + 1/N_{\text{cp}}) \cdot S \cdot d_{\max}$）不在持久化 KV 池里静态预留，而是从非 KV 激活工作区按当前活跃长度动态分配、层循环结束即释放（128K 仅占 ~0.19 GB，1M 约 1.48 GB）。

### 2.3 写路径、P→D 暂存与正交协同

- **本地过滤写入**：Prefill 算完当前 chunk 的 KV 并完成基线 CP 交换后，各卡仅根据 `owner(g) == r` 落盘自己负责的行，零额外写通信。
- **P→D 连续发送缓冲（Send-Buffer Staging）**：各卡并行发送自有块（单卡出口从 50.3 KB/tok 降至 6.43 KB/tok）。如果直接把非连续物理页暴露给 RDMA，会产生大量零散 scatter-gather 描述符；论文在辅助 CUDA stream 上先把自有块 pack 到连续 staging buffer，再发大块 RDMA 写入，128K L1 TTFT 在 $B=16$ 基础上又砍掉 **23.9%–25.4%**。
- **L2 HiCache 自动折叠 & PP/MTP 兼容**：L1↔L2 换出/回灌同样复用 `owner(g) == r` 本地过滤，Host DRAM 自动按 $1/N_{\text{cp}}$ 折叠；因为切分维度与层完全正交，PP（每 stage 独立套用映射）以及 HiCache + MTP 联合开启均无冲突。

## 3. 路线对比（对照论文 §2.3 / 表 1）

| 维度 | Native CP（全量复制） | SGLang `LAYER-SPLIT` | CP-KV Sharding |
| :--- | :--- | :--- | :--- |
| **切分维度** | 无（每卡全量复制） | 按 Transformer 层段切分 | 页正交 $B=16$ 块条带 |
| **逻辑 HBM 容量** | $1\times$（338.7K） | $6.85\times$（2.32M） | $6.68\times$（2.26M） |
| **读通信复杂度** | $0$（本地读） | $O(C_{\text{L1}})$ 全池广播 | $O(S_{\text{hit}})$ 活跃前缀收集 |
| **单 Chunk 冷启动** | $0$ | 仍做全池广播（慢 8–22%） | $0$（几乎无额外开销） |
| **L2 Host HiCache** | $N_{\text{cp}}\times$ 重复占用 | 按层切分（仅独立可用） | 自动 $1/N_{\text{cp}}$ 折叠 |
| **P→D 单卡出口** | 50.3 KB/tok（Rank 0 瓶颈） | 6.35 KB/tok | 6.43 KB/tok（带连续 staging） |
| **PP / HiCache+MTP** | 原生兼容 | GPU 不支持 PP；HiCache+MTP 越界 | 原生正交兼容 |

## 4. 关键实验数据与 Profiler 归因

基于生产级 GLM-5.3 集群（Cluster A: 8P+8D FP8 控变量测试；Cluster B: 4P+4D NVFP4 生产多轮测试）：

- **容量扩展**：
  - Cluster A（TP8+CP8）：HBM 逻辑容量 **6.68×**（338.7K → 2.26M）；
  - Cluster A（TP4×PP2+CP4）：PP 组合下 HBM 扩容 **3.30×**（543.6K → 1.79M，已做容量验证）；
  - Cluster B（CP4）：L1+L2 标称组合容量 **4×**（~5M → ~20M）。
- **单请求 NIAH TTFT（8K–512K）与 64K↔128K 交叉点**：
  - **长上下文（256K–512K）**：对比 `LAYER-SPLIT`，L1 命中 TTFT 快 **2.28–2.43×**，L2 命中最高快 **42.3%**；全长度 Cold Miss 均快 **8.3%–21.7%**；原生基线在 512K 直接 OOM。
  - **为什么 16K–64K 短上下文 L1 命中反而略慢（+7.5% / +24.5%）？**
    Null-AllGather 消融实验证实 16K–128K 内关掉 `AllGather` 数据搬运后 TTFT 波动仅 ±2%，说明**不是通信拖的**。Torch Profiler 归因指向两处非通信开销：
    1. **16K**：57 层非 Indexer 层耗时持平（<0.8% 差异），但 21 层 Indexer 慢了 1.25×，GPU idle 翻倍（55.9% vs 34.9%）——根因是上游 CP post-MQA 的两次串行同步 `AllGather` 叠加约 90 个额外的 host 侧 remap/event dispatch op；
    2. **64K**：66% 的延迟差距来自 PD 边界的前后处理与完成确认（占比 16.6% vs 8.2%）。
- **多轮生产 SLA（Cluster B，128K 起步 + 20 轮对话，SLA: P90 TTFT ≤ 10s, P90 TPOT ≤ 20ms）**：
  - 相比已开启全卡并行 P→D 的 Native+HiCache 基线，SLA 并发度提升 **3.5×**（24 → 84 并发），峰值输出吞吐提升 **2.14×**，热命中率稳定在 **98.66%**（逼近 98.69% 理论上限）。
  - Native 在 28 并发时就因容量溢出触发“淘汰雪崩”，而 CP-KV Sharding 在 88–96 并发先平滑进入“计算排队”，直到 128 并发才触及淘汰边界。

## 5. 思考

1. **Double Buffer 隐藏通信的 Roofline 边界**
   NVLink 带宽显著低于 HBM，在 Roofline 上意味着拐点更靠右、本身更难被计算掩盖。本架构在 ≤128K 下能藏住通信，靠的是**三重红利叠加**：Prefill 阶段极重的 MoE 计算（分子大）+ MLA+FP8 将单层 KV 压到平均仅 611.5 B/token（分母极小，128K 每层仅 ~70 MB）+ 节点内高带宽 NVLink。
   论文 §7.1 也明确了跌回 Comm-bound 的三条红线：
   - 前缀继续拉长到 **256K–512K+**：chunk 大小固定导致单层计算量不变，但 `AllGather` 随 $S_{\text{hit}}$ 线性增长，通信占比会从 10%–18% 涨到 **60%–70%**；
   - 换成 **KV-to-FLOP 更高的稠密 GQA 模型**；
   - **跨节点 RDMA CP（$N_{\text{cp}} > 8$）**，带宽再掉一个数量级。
2. **静态映射的碎片倾斜与动态 Scratch 峰值**
   去掉目录换来零协调开销，但代价是必须同构固定 CP 组；极端多轮 Radix 淘汰下如果各卡剩余块数不均，会拉大 `AllGather` 的 `n_pad` padding；同时高并发把大量长前缀合进同一个 prefill batch 时，动态 scratch 会按 $\sum S_{\text{hit}, i}$ 线性叠加，需要调度器做显存准入控制。
3. **端到端短板迁移**
   Prefill 扩容 4–7× 后，端到端 1M 服务的瓶颈会立刻转移到 **Decode 侧 KV 池容量**（如 Cluster A 的 Decode 池仅 563.9K，卡死了 1M 端到端测试），以及 L2 重载时 host 侧 `build_evict` 元数据构建开销（隔离 trace 中占 L2-L1 增量的 ~79%，而实际 DMA stall 为 0%）。

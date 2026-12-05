# Minpiece 词表选择的精确相互作用实验

在基线提交 `5029d290f4ac15f1fcfd00e9a4c00f8aeca43471` 上开发。本页记录上一轮实验，使用独立构建的种子训练器。[本轮默认训练器](compiled-training.md) 采用新的词表交换算法。默认参数仍是额外词表预算 K 和最长字节数 L（默认 24）。实验模式包含一个速度优先的初始词表训练器，再对最终邻域做精确优化。

## 使用

```sh
make -j all research-tools
OMP_NUM_THREADS=1 python3 research/train_refined.py train.bin 8192 refined.vocab 24
./encode refined.vocab test.bin blocks ids.bin
./decode refined.vocab ids.bin recovered.bin
cmp test.bin recovered.bin
```

已有模型可用 `--base existing.vocab` 跳过初始训练。候选数按已实现词表大小的平方根取整，每侧最多这么多。替换仅在所有阶段成功后发生。训练和精确细化受 100,000,000 字节地址空间限制。仅比较候选词的选择时，可使用下面的接口指定研究窗口宽度。

```sh
research/tables existing.vocab train.bin 30 24 words.tsv factors.tsv
python3 research/exact_exchange.py factors.tsv
research/tables --all small.bin 16 2 all-words.tsv all-factors.tsv
python3 research/exact_exchange.py all-factors.tsv
python3 research/check_exact.py
```

第一种模式冻结其余旧词，取 30 个最少使用的旧词和最多 30 个从原切分中提出的新词，在这些开关中精确选 30 个。保持旧词是可行解，所以训练 token 数不会增加。后一种模式纳入每个记录中全部长度 2 到 L 的不同子串，给出全局最优值。精确求解器输出最少 token 数和见证（十进制掩码）。没有对整部小说的全部子串做全局最优证明。Python 参考研究程序面向 3.10+。

## 推导

若全体可用词都没有跨过某字节边界，任意词表子集的最短路径在此处分开。对每个片段求它在各种局部词表下的精确最短路长度，相同作用域求和。设这个局部表为 T，对可选词集合 S 做子集 Möbius 反演得到

    c(S) = Σ_{B⊆S} (-1)^(|S|-|B|) T(B).

因而整份语料的成本恰好是所有局部带符号系数之和，对应的单项式是词开关的乘积。系数为零的交互被严格消除。余下的非线性项确定连通分量；每个分量给出选择 j 个词时的最小代价，以预算为维度做 min-plus 卷积。较大分量尝试固定一个开关，分成选与不选两种情况，再分解剩余图；求解器同时记录可复核的词表见证。局部表宽超过 20，或大于 20 的连通分量找不到单开关分隔时，当前研究实现可明确停止。这个限制不代表数学上的不可解。

灵感来自 Anthropic 原文 §2.2 的跨割接口压缩及 OpenAI 的精确代数重写。这里直接在整数 token 成本函数上变换，先建立逐个词表成立的恒等式，再做最小化。子集反演、图分解和预算动态规划均为已有技术。没有把有符号的计数公式直接替换成最小化运算，也没有一般次指数时间保证。

## 上一轮实验记录（b128148）

下表与本目录的 full-training.csv、evidence.csv 对应当时的实现。[当前版本的完整训练数据](compiled-training.md) 单独列出。

测试环境为 AMD EPYC 9V74，GCC 14.2，Python 3.12.16，OR-Tools 9.15.6755。单线程、同机，三轮取墙钟中位数。Python 库导入排除在小求解器比较之外。端到端完整训练包括程序启动和模型落盘。完整训练峰值取三轮最大值。训练与留出数据的散列与仓库 benchmarks/README.md 完全一致。固定种子的工程试验和这个历史留出集用于本轮开发。

| 任务 | 本方法 | 对照 | 结果 |
|---|---:|---:|---|
| 真实语料，在已经得到的 60 开关局部表上选 30 | 3.40 ms（含表读取与变换） | 原表 Element 约束 CP-SAT 1814.95 ms；同一精确多项式 CP-SAT 6.03 ms | 三者均为 2,194,223 |
| 上一行从已有模型与原始记录开始，至得到最优值 | 0.702 s | 构表中位数 0.699 s，再运行相应 CP-SAT | 不含双方共同的最终模型写出 |
| 合成五个奇环，全部 29 词中选 15 | 2.63 ms | 直接二元覆盖 CP-SAT 258.98 ms；专门利用环结构的 DP 约 0.34 ms | 全局最优 282 |
| Python 关键字全部子串，K=16，L=2 | 52.23 ms | 区间选择 CP-SAT 112.84 ms | 全局最优 131,837 |
| 同上，L=3 | 4.854 s | 区间选择 CP-SAT 0.262 s | 全局最优 105,297 |

后两行包含 35 个关键字的 58,037 次出现，依据安装的 Python 标准库顶层源文件统计。CP-SAT 对相同记录按频数合并。完整的真实训练加速远小于子问题加速。基线 8.045 s、49,220 KiB、训练 2,196,123、留出 581,241；实验流程 7.1318 s、44,200 KiB、训练 2,195,181、留出 581,062。均输出 8,192 个多字节词条。速度和内存还受初始词表的剪枝批次、后缀位置分批存放、匹配器构建方式影响。额外的精确细化阶段本身需要时间。

真实 60 开关：原始共同出现关系中最大组有 39 个词，消去零交互后最大组为 8，仅有 16 个二次项、1 个三次项。只按各词单独收益排序给出 2,194,348，比精确解多 125。把普通基线词表作为起点、固定其余部分时，原训练计数为 2,196,123；用原生编码器重新读取见证词表，得到训练 2,194,223、留出 580,914。上表完整实验流程使用速度优先的起点，以及自动计算的 90+90 窗口，两组结果各自对应不同实验。

## 复核

`evidence.csv` 与 `full-training.csv` 给出逐轮数据。未附小说原文。`mixed60-factors.tsv` 提供独立重跑主要精确子问题所需的全部局部成本表。

```sh
python3 research/exact_exchange.py research/mixed60-factors.tsv
python3 -m pip install ortools==9.15.6755
python3 research/compare_exact.py research/mixed60-factors.tsv
python3 research/fixtures.py
research/tables --all cycles5.bin 15 2 cycle-words.tsv cycle-factors.tsv
python3 research/exact_exchange.py cycle-factors.tsv
PYTHONPATH=research python3 -c "from interval_baseline import solve_three_byte_coverage; print(solve_three_byte_coverage('cycles5.bin',15))"
make test
```

理论背景：[Tokenisation is NP-Complete](https://aclanthology.org/2025.acl-long.1365/)、[Anthropic 论文](https://hexagonmath.org/2610.00577)、[OpenAI 原稿](https://github.com/openai/math/tree/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026)。

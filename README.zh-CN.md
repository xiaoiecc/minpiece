# Minpiece

Minpiece 训练一个共享的字节词表，使一批记录切分后的 **token 总数尽量少**。每个 token 的代价都是 1。用户给出额外词条预算 `K`，最长词长默认 24 字节，可显式指定。另有 256 个固定字节 token，任意字节都能无损往返。

给定词表，编码器能求出每条记录的最短切分。训练词表时，`K=1` 有全局最优保证；`K>1` 使用启发式搜索。在 120 组可穷举的小语料上，本版在两个预算下分别有 120 组、88 组达到最优。

## 用自己的文件训练

构建需要 64 位小端 Linux、GCC、OpenMP 和 GNU Make。打包工具、测试和参考编码器需要 Python 3.9 或更高版本。下面用仓库自己的两个文件做一次完整往返。

```sh
git clone https://github.com/xiaoiecc/minpiece.git
cd minpiece
make -j
python3 tools/pack.py --lines corpus.bin README.md train.cpp
./train corpus.bin 128 model.vocab
./encode model.vocab corpus.bin blocks ids.bin
./decode model.vocab ids.bin recovered.bin
cmp corpus.bin recovered.bin
make test
```

可以把两个输入文件换成多篇文档。默认每个文件是一条记录；加 `--lines` 后每行是一条记录，换行符保留。训练器汇总所有记录，词条不能跨越记录边界。显式指定词长可用 `./train corpus.bin 128 model.vocab 48`。只需统计 token 数时，运行 `./encode model.vocab corpus.bin count -`。

## 选词依据

编码时先保证 token 数最少。若有多条最短路径，比较整条路径上各 token 的 `log1p(训练出现次数)` 之和。与最高分相差不超过 `1e-10` 的候选取末尾 token ID 最小者。例如对 `abc`，`ab｜c` 和 `a｜bc` 的块数一样；哪种切分胜出取决于这四个词条的训练频次。

词表确定后，训练器额外扫描一遍训练记录。该遍从全零频次开始，用最少 token 数和最小末尾 ID 得到初始切分，统计包含单字节在内的所有词条。新词表将频次随词条一起保存。读取没有频次的旧词表时按零计数处理，因此重新编码时平局结果可能改变；已有 ID 仍可解码为原字节。

一个长为 $l$ 的词用一次，就比逐字节切分省 $l-1$ 个 token。若预算只有一个词，找到它最多能用的互不重叠次数 $r$，比较所有合法词的 $(l-1)r$ 即可得到全局最优词。

较大预算下，训练器按公共前缀的出现次数发现候选，在反向区间图上计算最短路，先成批缩小词表，再提出一进一出的交换。若候选词都不能跨越一处边界，两侧的最短切分成本就可以相加。只受一个交换影响的片段可以预先算成一个数，其余片段只在相关交换时重新计算。每次接受交换都能减少完整训练集的 token 数。候选发现、提案顺序和停止条件仍会影响最终词表。

[完整训练改造、实测与复跑说明](research/compiled-training.md)

训练进程将 Linux 虚拟地址空间限制在 **100,000,000 字节**。记录长度、语料大小和线程数都会影响能否在限额内完成。可用 `OMP_NUM_THREADS=4 ./train ...` 控制线程。编码和解码独立于这个训练限额。

## 与 BytePiece、BPE 的实测对照

中文和英文小说加 pytest 源码的留出集共 2,354,521 字节。三者都学到 8,192 个多字节词条。下表耗时测自加入词频统计之前的版本。训练时间取三次运行的中位数，峰值 RSS 取 9 核三次运行中的最大值，单位为十进制 MB。

| 分词器 | 留出集 token 数 ↓ | 单核训练 | 同 9 核配额训练 | 9 核峰值 RSS |
| --- | ---: | ---: | ---: | ---: |
| Minpiece | 580,056 | 9.46 秒 | 3.57 秒 | 53.47 MB |
| BytePiece 0.8.0 | 646,441 | 4.57 秒 | 1.74 秒 | 245.50 MB |
| Hugging Face byte-level BPE 0.22.1 | 605,224 | 12.33 秒 | 23.45 秒 | 886.28 MB |

在这份留出集上，Minpiece 比 BytePiece 少用 10.27% 的 token，比 BPE 少用 4.16%。BytePiece 在单核、9 核下训练都最快。三者使用各自原生编码器；Minpiece 的最长词为 24 字节，BytePiece 配置为 36，BPE 沿用库的默认词长设置。

[基准复跑说明和原始计时](benchmarks/README.md) · [英文算法与格式说明](README.md) · [MIT 许可证](LICENSE)

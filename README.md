# 基于残差式自适应频域融合的序列推荐算法研究

在 [ReChorus](https://github.com/THUwangcy/ReChorus) 中复现 AAAI 2024 的 [BSARec](https://arxiv.org/abs/2312.10325)，用有界残差门控调整频域与注意力分支的权重。实验回答两个问题：限制门控幅度能否改善下一物品排序？训练完成后，按用户动态调整是否仍有必要？

**2 个数据集 × 8 个模型 × 3 个随机种子，共 48 次独立训练、2,184 轮。** 所有配置均触发验证集早停。相对固定融合，残差门控在 Grocery 上的 NDCG@20 提高 2.26%，在 MovieLens-1M 上下降 0.34%。不同数据集上的结论并不相同。

[结果解读](结果解读.md) · [实验与复现说明](收敛实验说明.md) · [模型源码](src/models/sequential/BSARec.py) · [完整训练记录](results/converged/runs.csv) · [汇总表](results/converged/summary.csv) · [交互报告源码](收敛实验.html)

下载项目后直接用浏览器打开 `收敛实验.html`，可以离线切换数据集、随机种子和对照模型，查看验证曲线与早停位置。GitHub 文件页只显示 HTML 源码。

## 1. 主结果

表中数值是三个种子（42、43、44）在测试集上的均值。NDCG@20 同时给出样本标准差。每位用户有一个目标，按全物品集排序，排除填充编号和所有已见项。

| 模型 | Grocery HR@20 | Grocery NDCG@20 | ML-1M HR@20 | ML-1M NDCG@20 |
|---|---:|---:|---:|---:|
| GRU4Rec | 0.10973 | 0.04860 ± 0.00067 | 0.34768 | 0.16738 ± 0.00171 |
| SASRec | 0.13575 | 0.06531 ± 0.00051 | **0.39012** | **0.19199 ± 0.00158** |
| Attn | 0.13732 | 0.06573 ± 0.00070 | 0.38427 | 0.18668 ± 0.00162 |
| Freq | 0.14202 | 0.06754 ± 0.00096 | 0.37936 | 0.18007 ± 0.00304 |
| Global | 0.14329 | 0.06911 ± 0.00086 | 0.38289 | 0.18071 ± 0.00472 |
| Adaptive | 0.14397 | 0.06860 ± 0.00118 | 0.37666 | 0.17910 ± 0.00180 |
| BSARec | 0.14177 | 0.06841 ± 0.00139 | 0.38162 | 0.18188 ± 0.00187 |
| Residual | **0.14663** | **0.06995 ± 0.00111** | 0.38140 | 0.18126 ± 0.00369 |

![种子 42 的两个数据集验证 NDCG@20 曲线](figures/curve.png)

Grocery 上三个种子均优于原版，平均差为 +0.001545，按用户配对重采样的 95% 区间为 [0.000811, 0.002277]。ML-1M 上只有一个种子占优，平均差为 −0.000621，区间为 [−0.002485, 0.001188]。这些区间以已训练的三个种子为条件。各基线采用统一训练设置，未逐一搜索最优参数。

## 2. 模型与消融

![残差式自适应频域融合的序列推荐结构](figures/arch.png)

对每一层输入做掩码均值池化，得到历史向量 p。原版的频域分支比例为 α₀，残差版采用下式，λ 在正式训练前固定为 0.5。

$$
\alpha=\sigma\left(\log\frac{\alpha_0}{1-\alpha_0}+\lambda\tanh(w^\top p+b)\right),\qquad
Y=\alpha F+(1-\alpha)A
$$

F 为频域分支输出，A 为因果自注意力输出。每层的 w 和 b 从零初始化，起点与原版相同，两层只增加 130 个可训练参数。原模型高频缩放仍按通道学习。Global 只学习层级常数，Adaptive 自由预测融合的对数几率，Attn 和 Freq 只使用一路的输出。

在固定训练权重后再用验证集均值替换动态门控，两套数据上 NDCG@20 的平均分差的绝对值都小于 0.00005。这个干预检验推理时的作用，不能代替从头训练的结构消融。详见 [门控干预](results/converged/interventions.csv)、[用户配对比较](results/converged/paired.csv) 和 [历史长度分组](results/converged/history_paired.csv)。

## 3. 不训练也能核验结果

在仓库根目录执行。只需 Python 标准库，无需下载数据或安装 PyTorch。

```bash
python verify_results.py
```

预期输出为 `PASS: 48 runs, 2184 epochs, 16 summaries, 14 paired comparisons`。脚本核对逐轮验证记录、最佳轮次、早停、测试指标、均值、样本标准差和配对差值。涉及逐用户排名的置信区间需要重训生成明细后重新计算。

## 4. 安装与准备数据

正式环境为 Windows、Python 3.13.12、PyTorch 2.6.0+cu124、RTX 4060 Laptop GPU。以下示例在 PowerShell 中执行，其他环境可按平台选用兼容的 PyTorch 版本。

```powershell
git clone https://github.com/eihei-233/Residual-BSARec.git
cd Residual-BSARec
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-bsa.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python src/check_bsa.py
python prepare_bsa.py
python src/check_prefixes.py
```

`prepare_bsa.py` 从固定版本的 ReChorus 下载 [Grocery](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food) 划分文件，从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载 MovieLens 1M 并校验 SHA-256。若已有数据，可将 Grocery 的 train.csv、dev.csv、test.csv 放入 `data/Grocery_and_Gourmet_Food/`，再运行 `python prepare_bsa.py --archive 路径/ml-1m.zip`。请遵守各数据源的使用条款。

| 数据集 | 用户 | 物品 | 交互 | 训练前缀 | α₀ / c / 头数 |
|---|---:|---:|---:|---:|---|
| Grocery | 14,681 | 8,713 | 151,254 | 117,514 | 0.7 / 5 / 1 |
| MovieLens-1M | 6,040 | 3,416 | 999,611 | 267,884 | 0.3 / 9 / 4 |

电影数据按论文表 6 配置。Grocery 未列入原文，沿用 Beauty 参数。每位用户最后两条记录用于验证和测试。训练时截取最近 50 条训练事件构造前缀，包含空前缀。数据校验文件见 [Grocery](results/converged/Grocery/data_info.json) 与 [ML-1M](results/converged/ML1M/data_info.json)。

## 5. 运行实验

**CPU 快速检查**只取 512 个训练前缀，运行一轮，不能与正式结果比较。

```bash
python src/run_bsa.py --device cpu --datasets Grocery --models Residual --cap 512 --epochs 1 --out results/smoke
```

**GPU 正式复现**使用独立的输出目录，保留仓库自带的原始结果。若只想验证单个模型，可先运行 `python src/train_fully.py --models Residual --datasets ML1M --seeds 42 --out results/one`。

```bash
python src/train_fully.py --check-graph --datasets ML1M --models Residual BSARec GRU4Rec SASRec
python src/train_fully.py --out results/repeat
python src/assess_residual.py --out results/repeat
python analyze_full.py --out results/repeat
python full_report.py --out results/repeat
```

训练使用 50 步历史、64 维嵌入、两层 BSA、批量 256、Adam 学习率 0.0005 和全词表交叉熵。验证 NDCG@20 连续 10 轮未严格提升则早停，最多 200 轮。重启同一命令会跳过已完成的训练并恢复检查点。若 GPU 不支持计算图，可用 `--eager` 和新输出目录。最后一条命令需要完整 48 组结果，会重新生成根目录的交互报告。

## 6. 目录与来源

- [src/models/sequential/BSARec.py](src/models/sequential/BSARec.py) 实现频域支路、注意力、门控与预测。 [src/train_fully.py](src/train_fully.py) 管理 GPU 训练、验证选模与检查点。
- [results/converged/](results/converged/) 保存逐次指标、日志和按数据集与种子归档的配置、验证曲线。计时含设备待机，不宜用来比较模型速度。
- 本仓库只包含本实验依赖的 ReChorus 模块，保留 [上游 MIT 许可](LICENSE)。框架基于 [THUwangcy/ReChorus 固定版本](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5)，增加全物品打分与空历史处理。TiSASRec 保留供前期试验入口加载，未计入 48 组正式结果。
- 论文与代码参考 Shin 等的 [BSARec 原文](https://doi.org/10.1609/aaai.v38i8.28747)、[官方实现](https://github.com/yehjin-shin/BSARec/tree/c80bdc0f1a889b78fe9a27e2058389cc84caea84) 和 Li 等的 [ReChorus2.0](https://arxiv.org/abs/2405.18058)。如需同权重校验，准备好数据后执行 `python src/check_bsa.py --reference-src 作者仓库/src`。
- 未分发原始数据、逐用户结果、模型权重或带身份信息的课程论文。权重和逐用户结果由本地训练生成。

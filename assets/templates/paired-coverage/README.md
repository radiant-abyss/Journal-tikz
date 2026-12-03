# 配对效应与达标比例

准备 CSV，每行是一名独立对象。`subject` 为唯一编号，`first` 和 `second` 是该对象在两种条件下的同方向配对比值，均须为有限正数。可选 `stratum` 表示实验设计的分层。重复种子先按实验口径在对象内汇总。零分母或缺测需单独处理，使用配对差时应改用线性尺度和差值的估计量。

在模板目录运行 `python prepare.py synthetic.csv --threshold 0.5`，再运行 `xelatex figure.tex`。换数据时替换 CSV，编辑 `labels.tex` 中的条件、分子和分母。若两个条件各有不同的样本集合，应明确另行分析的对象和分母。

上图是准确的经验累积分布，重复值在同一横坐标累积。阈值计数包含恰好等于阈值的样本。下图点为各独立对象等权的配对几何均值，横线为 95% 百分位自助区间。两列用相同的重抽样索引，有分层时在层内保留原样本数。默认 10000 次重抽样，随机种子 591205，可以用 `--draws`、`--seed` 复现研究的设置。遇到单对象层，仅显示点估计。全部计算值、样本中位数、分层大小、阈值和重抽样设置记录在 `coverage-data/summary.json`。编译需要输出目录、两个 TeX 文件和 XeLaTeX；数据处理需要 NumPy。

参考 [Matplotlib 的经验累积分布示例](https://matplotlib.org/stable/gallery/statistics/histogram_cumulative.html) 和 [DABEST 的效应量图](https://acclab.github.io/DABEST-python/tutorials/01-basics.html)。本模板将这两种读图方式放到同一横轴上；估计量与区间算法见上文。

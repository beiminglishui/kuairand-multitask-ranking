# 短视频多目标精排｜分任务长序列检索与梯度冲突分析

[![Synthetic checks](https://github.com/beiminglishui/kuairand-multitask-ranking/actions/workflows/tests.yml/badge.svg)](https://github.com/beiminglishui/kuairand-multitask-ranking/actions/workflows/tests.yml)

**长播与点赞应该看同一份历史吗？** 在 KuaiRand-27K 上，让两个任务从同一批历史曝光中分别挑选相关事件，再与共用一份历史的模型比较。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ranking-dark.png">
  <img src="docs/figures/ranking.png" alt="近期曝光经 DIN 提取短期兴趣。长期历史经同一候选池分任务打分，长播和点赞各选 Top-K 后分别经过 ESU，与共享输入一起送入两层 PLE，输出两项预测。" width="900">
</picture>

图中 D 组各取 Top-K。C 组先融合两路排名，再把同一份 Top-K 送入两套 ESU。

- **检索对照**　两组复用候选池和两套冻结分数，每个任务读取相同条数的历史。另设一组交换两路历史并重训，检验任务与历史是否匹配。
- **优化对照**　交叉改变检索和 PCGrad，按参数块记录投影前的梯度、门控和标签分布。用配对 Bootstrap 估计长播 GAUC 与点赞 AP 的差异区间。
- **实验状态**　已在 CPU 上用合成数据执行训练、分析、续训和压测。真实数据效果、成本、显著性与 GPU 性能均待验证。仓库不含数据或模型权重。

[快速启动](#快速启动) · [数据协议](docs/data_protocol.md) · [模型实现](docs/architecture.md) · [对照设计](docs/experiment_design.md) · [统计方法](docs/evaluation.md) · [复现与成本](docs/reproducibility.md)

## 模型与检索

DIN 建模近期兴趣。长期分支借鉴 SIM，按作者、标签和时间近邻初筛，每个任务最多保留 128 条历史，以候选视频为查询做多头注意力。两层 PLE 混合共享与任务专家。训练使用带掩码的 BCE，PCGrad 只在训练时修正指定共享参数的梯度。实现包括完整的数据回放、按时间前向的折外打分、可恢复训练、逐请求审计与统计分析。

## 如何读实验

| 组别 | 打分与历史 | 回答的问题 |
|---|---|---|
| Single / Matched | 长播单路，分别用单塔或保留完整 PLE 仅优化长播 | 联合训练与模型容量有何影响 |
| A | 长播打分 m 次，两任务共享 | 单打分器基线 |
| B | 长播打分最多 2m 次，扩展同一初筛池 | 多看候选是否有帮助 |
| C0 / C1 | 两路共 2m 次，融合成一份历史 | 普通更新 / PCGrad |
| D0 / D1 | 同样 2m 次，每任务独立选历史 | 普通更新 / PCGrad |
| Swap | 对调 D0 两路入选历史，重新训练 | 固定并集、交集与长度后，任务匹配是否重要 |

m 是请求实际初筛池长。C 与 D 都运行两套任务 ESU。每个种子在常规验证集用相同训练预算比较加权 RRF、归一化融合和各取半数后去重补齐，再将胜出的规则固定给 C0 和 C1。检索主效应是两种更新下 D−C 的平均值，交互项是 (D1−D0)−(C1−C0)。整套方案 D1−A 同时改变多项条件。

## 快速启动

在仓库根目录使用 Python 3.11+。建议先创建独立虚拟环境。GPU 环境按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/) 安装匹配的版本。

```shell
python -m pip install -e ".[test]"
python -m pytest -q
kr demo
kr benchmark -c configs/experiments/demo.toml --arm D1 --batch 1 --iterations 50
```

`kr demo` 创建小型随机日志并运行全部实验组。默认缩短序列和训练周期，标签没有植入组间优势。打开 `runs/demo/17/report.json` 查看常规和随机曝光、四格效应及分组区间，`D1/training.json` 包含逐块诊断。三种子演示用 `kr demo -c configs/experiments/demo_three.toml`。

## 使用 KuaiRand-27K

自行从[官方页面](https://kuairand.com/)获取并解压，将四个标准日志、一个随机日志和视频基础表置于 `data/KuaiRand-27K/data`，或修改 [数据配置](configs/data/27k.toml) 的 `raw`。不读取全月视频统计或用户画像。按 UTC+8 校验毫秒与自然日，保留未点击和未点赞的有效曝光，分别掩码缺失标签。

| 2022 年 | 用途 |
|---|---|
| 04/08–04/14 | 累积历史 |
| 04/15–04/28 | 常规训练，逐窗冻结检索器 |
| 04/29–05/03 | 常规验证，选择融合 |
| 05/04–05/08 | 常规测试，另报随机曝光 |

同一用户同一毫秒只读严格更早的快照。当日反馈未知，上一自然日起视为成熟。1/3/7 天偏好按已结束自然日生成。随机日志始于 04/22，受限视频池上的表现不能直接外推到任意线上策略。

```shell
kr run -c configs/experiments/pilot.toml
kr prepare
kr pretrain
kr run
kr analyze
kr benchmark --arm C0 --batch 1 --warmup 50 --iterations 500
kr benchmark --arm D0 --batch 1 --warmup 50 --iterations 500
```

先检查 pilot 的数据覆盖和成本。`kr run` 自动执行尚未完成的准备、打分、训练和分析。默认全量配置对每个种子持久化分数，**每亿条目标约 462 GB**，另需原始文件、分片、临时空间及预测存储。空间不足时在每条全量命令追加 `-c configs/experiments/replay.toml`，逐分片重算并校验指纹。切换设备或配置需独立工作目录。详见[运行手册](docs/reproducibility.md)。

## 指标与限制

长播 GAUC 仅保留同时有正负标签的用户，按有效曝光数加权并报告覆盖。点赞 AP 以全局同分阈值累计精确率。用户配对重采样保留重复次数，三个种子另报训练波动。按训练期 Jaccard 分组重算指标，分组 AP 无法加权还原全局 AP。

公开日志没有反馈到达时间，内容标签的历史版本也不可见。检索器以曝光标签弱监督学习历史相关性，离散 Top-K 不接收下游反向梯度。哈希桶会发生碰撞。单机实现的倒排构建、分数 I/O、全局排序与重复抽样都可能成为瓶颈。

## 代码导航

| 位置 | 内容 |
|---|---|
| [configs](configs) | 数据、模型、实验与敏感性覆盖配置 |
| [data.py](src/kuairand_ranking/data.py) · [features.py](src/kuairand_ranking/features.py) | DuckDB 分片、时点特征与反馈掩码 |
| [retrieval.py](src/kuairand_ranking/retrieval.py) · [models.py](src/kuairand_ranking/models.py) | GSU、冻结打分、历史选择、DIN、ESU、PLE |
| [training.py](src/kuairand_ranking/training.py) · [gradients.py](src/kuairand_ranking/gradients.py) · [diagnostics.py](src/kuairand_ranking/diagnostics.py) | 续训、投影和分组诊断 |
| [experiments.py](src/kuairand_ranking/experiments.py) · [evaluation.py](src/kuairand_ranking/evaluation.py) | 比较实验、统计检验与报告 |
| [benchmark.py](src/kuairand_ranking/benchmark.py) · [audit.py](src/kuairand_ranking/audit.py) | 性能与历史选择审计 |
| [tests](tests) · [CI](.github/workflows/tests.yml) | 无真实数据的自动校验 |

## 参考资料

- Gao et al., [KuaiRand](https://doi.org/10.1145/3511808.3557624), CIKM 2022 · [字段说明](https://kuairand.com/)
- Zhou et al., [Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978), KDD 2018
- Pi et al., [Search-based User Interest Modeling with Lifelong Sequential Behavior Data](https://arxiv.org/abs/2006.05639), CIKM 2020
- Tang et al., [Progressive Layered Extraction](https://doi.org/10.1145/3383313.3412236), RecSys 2020
- Yu et al., [Gradient Surgery for Multi-Task Learning](https://arxiv.org/abs/2001.06782), NeurIPS 2020

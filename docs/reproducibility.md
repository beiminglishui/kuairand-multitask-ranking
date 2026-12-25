# 复现与容量规划

## 运行入口

在仓库根目录安装 `python -m pip install -e ".[test]"`。`kr` 是 `kuairand_ranking.cli:main` 的命令行入口。配置依次合并 data/27k.toml、model/base.toml、experiments/full.toml 和显式给出的每个 `-c`。`demo` 自动先加 demo.toml。后续命令必须传入同一组有效配置。自定义路径可放入受忽略的 `local.toml`，Windows TOML 路径建议用正斜杠。

```shell
kr demo
kr analyze -c configs/experiments/demo.toml
kr audit -c configs/experiments/demo.toml --arm D0
kr demo -c configs/experiments/demo_three.toml
kr demo -c configs/experiments/demo_shapes.toml
python -m pytest -q
python -m ruff check src tests
```

三种子演示与原尺寸演示分别写入独立目录。原尺寸演示保持小 embedding 和合成请求，使用 50 / 10,000 / 128 的序列边界，采用分片重算。超过一万条的窗口截断另见 `test_long_history.py`。

## 真实数据

按[数据协议](data_protocol.md)放置官方文件。pilot 按 user_id 对 101 取余为零选用户，保留全部日期与用户内事件。它仍需扫描 CSV 和视频维表。先在小规模评估候选长度、正例覆盖、磁盘峰值和每秒处理量。

```shell
kr run -c configs/experiments/pilot.toml
kr prepare
kr pretrain
kr run
kr analyze
kr audit --arm D0
kr benchmark --arm A --batch 1 --warmup 50 --iterations 500 --concurrency 1
kr benchmark --arm C0 --batch 1 --warmup 50 --iterations 500 --concurrency 1
kr benchmark --arm D0 --batch 1 --warmup 50 --iterations 500 --concurrency 1
kr benchmark --arm D1 --batch 1 --warmup 50 --iterations 500 --concurrency 1
kr benchmark --arm D1 --batch 32 --warmup 20 --iterations 100 --cached
```

`audit` 可选，另存所选实验臂的逐请求历史 ID，体积大。`analyze` 从逐行预测重算统计。默认 CPU。GPU 需安装匹配驱动与 PyTorch，每条相关命令都加 `--device cuda --work runs/gpu`。所有命令都校验运行清单，请保留原始输入。若需节省缓存空间，从开始就在每步加入 `-c configs/experiments/replay.toml`。可直接运行以下独立敏感性实验，每个命令包含完整的训练、验证与测试。

```shell
kr run -c configs/experiments/exposure.toml
kr run -c configs/experiments/delay.toml
kr run -c configs/experiments/standard.toml
```

## 产物与恢复

| 位置 | 含义 |
|---|---|
| manifest.json / coverage.json | 生效配置、Git 版本、源码与输入哈希、依赖和环境、时窗计数 |
| raw_parts / shards | 用户分片 Parquet、事件数组、严格前缀和滚动特征 |
| 种子/scores/折起始日 | 自 1970 年起的日序号、训练截止日、冷启动标识、两套权重、候选与分数 |
| validation.json / thresholds.json | 验证试验与胜出规则、训练期冻结阈值 |
| 实验臂/last.pt / batches / training.json | 模型与 Adam、轮次与批偏移、每批损失与标签、固定批次梯度、耗时与显存 |
| group_diagnostics.json | C0 与 D0 最终模型的分组训练批诊断 |
| test.parquet / random.parquet | 逐请求标签、预测、候选量、有效打分量、不同事件数、预算缺口 |
| report.json / reanalyzed.json / seeds.json | 每种子点估计与区间、重算报告、跨种子对照 |
| benchmark-*.json / audit | 延迟原始样本与汇总、可选请求审计 |

同一工作目录只启动一个写入进程。中断后重跑原命令。原始分区完成前中断会保留 interrupted 目录并从 CSV 重建，随后按已完成分片恢复。检索器按折保存，折内未完成时从前一折恢复、复用已完成分片。下游按 checkpoint_steps 和轮末原子换入检查点，固定种子重建分片和批次顺序。模型没有训练时随机层。预测未完成时重写该文件。清单变化会拒绝继续，请换工作目录。GPU 跨版本不保证逐位一致，重算指纹不符时会停止。

## 容量与时间

- CSV 连接和外部排序依赖 DuckDB 临时磁盘。memory 是 DuckDB 的预算，无法约束整个进程。特征生成一次载入一个用户分片，Python 倒排对象另占内存。默认 4 个标签时事件、前缀、滚动与可见索引合计约 188 字节/曝光，另有 Parquet、临时数组与系统开销。
- 设 N 为每种子缓存的目标行数。每行持久化 2×pool 个 int32 ID、两列 float32 分数和 int64 行号，即 `N × (24 × pool + 8)` 字节。pool=192 时每行 4,616 字节，三种子空间相加。重算模式只保留行号、权重与指纹，在内存中按折和分片重建，增加重复扫描。遇到长尾分片可增加 shards。导出两套 K=128 的 ID 每行另约 1 KiB，压缩率依赖实际重复度。
- 训练每种子包含三个融合试验及其他八个模型。每步长序列张量与 batch、K、维度成正比。Adam 状态、稠密 embedding 梯度、共享梯度副本及保留计算图会增加显存。先缩小 batch 或桶数并重启整组对照。PCGrad 计算两次额外共享梯度。
- 统计每次读取一臂的一个评估窗，精确 AP 需要全局排序，内存约随评估行数线性增长。Bootstrap 复用排序但每轮仍需遍历适用行，大样本可能耗时很长。建议在内存充足的单机上分阶段运行。本项目没有多机调度或分布式训练。正式成本需按试跑外推再实测。

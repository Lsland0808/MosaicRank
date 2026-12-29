# 从归档核验到完整训练

所有命令均在仓库根目录运行。保留 Git 元数据，部分实验会把提交号写入输入清单。

## 1. 核验历史结果

运行 `bash run.sh verify`。脚本按场景、Track、模型分组，核对种子 2026、2027、2028，对照四份主表检查五项指标均值和 NDCG@10 的总体标准差，再从四个原始 p 值重算 Holm 校正。93 行逐种子成绩包括 Base 和融合输出，与训练阶段 96 次拟合的计数对象不同。归档未附逐请求预测，无法仅凭这些 CSV 重做 10,000 次请求级 Bootstrap。

按 [README](../README.md) 安装测试依赖。macOS 如遇 LightGBM 缺少 libomp，可运行 `brew install libomp`。测试覆盖时间隔离、同分边界、视觉输入、模型梯度、约束解码和断点恢复。[合成流水线](../baselines/benchmark/tests/test_pipeline.py)实际训练树模型，用模拟神经分数验证汇总与检验。单独运行该测试可用以下命令。

```bash
(cd baselines/benchmark && python -m pytest -q tests/test_pipeline.py)
```

## 2. 准备完整实验环境

完整训练使用 Linux、Bash、GNU coreutils、flock、NVIDIA CUDA 与 nvidia-smi。建议用独立 Python 3.11 环境，安装匹配驱动的 PyTorch 后执行以下命令。依赖表用于建立运行环境，未锁定历史服务器的全部软件版本。

```bash
python -m pip install -r requirements-train.txt
bash run.sh setup
```

接入脚本从 [RED-Search/Qilin 固定提交](https://github.com/RED-Search/Qilin/tree/299c02667e1dc98dd8e62aa5e13a8e04a9d0363b) 取回基线源码、配置和 qrels，再应用 [本项目的差异补丁](../upstream.patch)。也可传入含该提交的本地 Git 仓库路径。已有目标目录时脚本停止，避免覆盖。上游 README 标注 MIT，所用快照中未找到独立 LICENSE 文件。上游文件、数据和模型分别按原作者条款使用，本仓库不打包分发它们。

将以下资源放在仓库根目录对应位置。大目录可用符号链接。保留原始 Parquet 分片顺序、笔记索引和图片相对路径。

|位置|来源和内容|
|---|---|
|`data/qilin/datasets/`|[THUIR/qilin](https://huggingface.co/datasets/THUIR/qilin) 的 search_train、search_test、recommendation_train、recommendation_test、notes、user_feat 各子目录，目录内为 Parquet|
|`data/qilin/image/`|解压后的封面，确保以 data/qilin 为根可解析 image_path|
|`models/qilin-official/bert-base-chinese/`|[BERT 中文模型](https://huggingface.co/google-bert/bert-base-chinese)|
|`models/qilin-official/Qwen2-VL-7B-Instruct/`|[Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) 的处理器、配置和权重分片|
|`models/Qwen2.5-3B-Instruct/`|生成式实验所需的 [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)。G0 可按 [固定版本和摘要](../baselines/e3/weights.py) 补取文件|
|`runs/`|输出、缓存和断点。Benchmark 执行阶段检查至少剩余 100 GiB，完整数据和中间产物需另计|

## 3. 按阶段执行

逐阶段检查日志、退出状态和完成标记。首次训练前可运行 `bash baselines/repro/queue.sh smoke smoke`。官方基线用 CUDA_VISIBLE_DEVICES 选择单卡，E1 推荐需要双卡，后续单卡脚本可用 QR_GPU 指定编号。Benchmark 的最后一个参数直接指定卡号。下列命令按顺序执行，遇错停止。

```bash
set -e
bash run.sh cross
bash run.sh dcn
# 可选的官方 VLM 对照，推荐全量结果在历史实验中缺失
# bash run.sh vlm
QR_GPU=0 bash run.sh e1-search
QR_GPU=0,1 bash run.sh e1-rec
for stage in vision search-mm rec-vision rec-mm joint; do
    QR_GPU=0 bash run.sh "$stage"
done
bash run.sh benchmark rec 0
bash run.sh benchmark search 0
```

|模块|输入、输出与核验点|
|---|---|
|[repro](../baselines/repro)|从官方 qrels 和本地数据运行 Cross-Encoder、DPR、DCN；沿用 runs/qilin-234 下的历史实验 ID，便于 E1 读取对照分数|
|[E1](../baselines/e1)|按 B/C/D、E、T1/T2 六折生成滚动初排。检查 coverage.json、pages.parquet 与各折预测。训练只使用预测窗口前已结束的请求|
|[E2](../baselines/e2)|搜索封面向量先于推荐生成，推荐复用重合向量。joint 生成互动和分时长停留标签、MT 审计表及联训消融|
|[Benchmark](../baselines/benchmark)|以 E1 分折向量、视觉缓存和 MT 标签为输入。两场景完成后检查 runs/benchmark/qilin-v1/reports，与 [历史 CSV](../results) 按模型和种子对照|

例如复现推荐 B4，先检查 [输入构建](../baselines/benchmark/inputs.py) 的时间与向量清单，再查看 [训练入口](../baselines/benchmark/run_benchmark.py) 和 [汇总规则](../baselines/benchmark/compare.py)。对照 [rec_B.csv](../results/rec_B.csv) 的 B4、PRM，最后核查 [配对检验](../results/paired_bootstrap.csv)。修改数据、代码或配置后请保留旧输出并切换到新的 runs 目录，避免复用旧标记。

## 4. 扩展实验

完成前述特征准备后，可分别运行两条路线。每个循环按依赖顺序执行。

```bash
set -e
for stage in ablate-rec ablate-search; do
    QR_GPU=0 bash run.sh "$stage"
done
for stage in g0 sft g3 g4 g4-short; do
    QR_GPU=0 bash run.sh "$stage"
done
```

[Phase 3](../baselines/phase3) 比较历史编码、损失和融合方式。[E3](../baselines/e3) 依次覆盖零样本解码、独立 SFT 与视觉续训、共享与梯度解耦、DPO 及短程验证。按 [阶段汇总](../results/stages) 对照历史结果，注意生成式合法率的分母与回退口径。

SMAR 在统一基准中使用双教师蒸馏适配版。可运行 `python baselines/benchmark/smar_audit.py /path/to/SMAR runs/smar-audit` 单独审计原协议。缺失清单见[实验报告](results.md)第 3.8 节，论文数字仅供参考。

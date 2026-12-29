# QilinRank · 多模态社区搜推整页重排

[复现指南](docs/reproduce.md) · [完整实验报告](docs/results.md) · [逐种子数据](results/seeds.csv) · [统计检验](results/paired_bootstrap.csv) · [阶段消融](results/stages)

在小红书 [Qilin](https://github.com/RED-Search/Qilin) 的同一组曝光候选上，研究如何用页内上下文、封面和历史行为改善搜索与推荐排序。测试集包含 **17,307 个请求、307,592 个候选实例**。相对按时间滚动训练的 Cross-Encoder，B4 的搜索和推荐 NDCG@10 分别提高 **3.7%** 和 **2.5%**。

## 统一评测结果

每行来自一个模型的三种子均值。A 使用页内信息，B 引入历史信息。Base 是两个 Track 共用的上游参照。

|场景|Track / 模型|NDCG@10|MRR@10|MAP@10|
|---|---|---:|---:|---:|
|搜索|Base|0.5276|0.5299|0.3999|
|搜索|[A · MT](results/search_A.csv)|0.5469|0.5514|0.4196|
|搜索|[B · B4](results/search_B.csv)|**0.5471**|**0.5515**|**0.4197**|
|推荐|Base|0.6128|0.6030|0.4848|
|推荐|[A · RRF](results/rec_A.csv)|0.6280|0.6231|0.5014|
|推荐|[B · B4](results/rec_B.csv)|0.6280|0.6230|0.5015|

四组测试中，项目方法均取得组内最高 NDCG@10 均值。验证集预选的四组配对比较中，只有推荐 B4 对 PRM 通过 Holm 校正（Δ = 0.002909，95% CI [0.000960, 0.004914]，校正后 p = 0.0128）。搜索 Track B 的预选模型为 B1。比较限于统一输入下的适配实现。

## 方法与实验路径

```mermaid
flowchart LR
    A[搜索与推荐曝光页] --> B[六折滚动初排]
    C[Qwen2-VL 封面特征] --> D[缺图掩码与场景门控]
    B --> E[页内候选交互]
    D --> E
    E --> F[多目标 MT 与树模型融合]
    E --> G[B4 历史视觉注意力]
    B --> H[Qwen2.5 前缀约束解码]
    F --> I[统一重排评测]
    G --> I
    H --> J[合法率与质量评测]
```

- **时间与同分。** 官方训练请求中，搜索约 19.0%、推荐约 16.7% 未在测试开始前结束。按请求时间划分训练窗口，评测时对同分排列取期望，避免用原曝光序决定名次。见 [协议实现](baselines/benchmark/protocol.py) 和 [敏感性结果](results/sensitivity.csv)。
- **视觉与历史。** 全表 46.0% 的笔记缺少封面路径。分别研究[缺图掩码](baselines/e2/multimodal.py)、[搜推联训门控](baselines/e2/joint_scene.py)与[候选对历史的注意力](baselines/benchmark/personalization.py)。单独比较掩码与白图回退时置信区间跨零。
- **效率与生成。** [MT 和 B4 的单页 P95](results/efficiency.csv) 为 0.74–1.71 ms，不含上游和完整融合开销。自由解码每场景抽取 200 条，搜索和推荐合法率为 76.0% 和 82.5%。[约束解码](baselines/e3/constrained_decode.py)结合确定性回退后全量最终合法率为 100%，搜索有一次预算回退。生成式路线仍有秒级延迟。

## 本地快速验证

```bash
git clone https://github.com/Lsland0808/QilinRank.git
cd QilinRank
bash run.sh verify
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh demo
bash run.sh test
```

核验脚本只用 Python 标准库。示例与 CPU 测试使用合成数据，不需要下载 Qilin 或模型权重。示例中只有第三条候选被点击，三条同分时 NDCG@10 为 0.71031，将点击候选排到第一位后为 1。

**复现边界**　结果来自历史实验。本次整理验证本地测试与归档统计，未重新执行全量 GPU 训练。原协议 SMAR 缺少五个处理文件，推荐 VLM-7B 未完成全量评测。请参阅[复现指南](docs/reproduce.md)了解数据、模型、上游代码与运行顺序。

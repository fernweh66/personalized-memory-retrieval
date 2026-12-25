# 面向个性化智能体的上下文与时间感知记忆检索

同一位用户可能在不同场景下有相反偏好，也可能随时间改变想法。这个项目研究如何从八段历史会话中找出对当前请求仍然适用的证据。实验基于 CUPID，对比 BM25、MiniLM 语义检索、时间倒序及四种重排序方案。全程在本地运行，无需训练模型或使用 API 密钥。

**主要结果**　在 606 条留出请求上，联合重排序把 Hit@1 从 Dense 的 71.62% 提到 91.09%。201 条有明确偏好变化的请求中，旧偏好排在第一位的次数从 76 次降到 24 次。仍有 197 条在前三位同时命中新旧偏好，使用多段记忆时仍需处理冲突。

![首位命中与错误类型](reports/phase4/comparison.png)

## 实验结果

| 方法 | MRR | Hit@1 | Hit@3 | Recall@3 | nDCG@3 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.7904 | 65.35% | 92.41% | 73.93% | 0.6944 |
| Dense | 0.8414 | 71.62% | 98.51% | 84.08% | 0.7875 |
| Recency | 0.3419 | 8.25% | 43.23% | 28.92% | 0.2214 |
| Dense + Time | 0.8417 | 71.78% | 98.51% | 84.49% | 0.7900 |
| Dense + Context | 0.9186 | 84.98% | 100.00% | 90.80% | 0.8823 |
| Dense + Context + Global Time | 0.9418 | 89.60% | 99.34% | 92.78% | 0.9058 |
| **上下文内时间重排** | **0.9510** | **91.09%** | **100.00%** | **94.35%** | **0.9241** |

上下文分数来自请求和用户历史发言共享的词组。只有当两段会话与查询共享线索时，较新的会话才获得时间加分。方法、消融实验、置信区间和失败案例见[重排序报告](reports/phase4/重排序实验报告.md)。

## 从零复现

使用 Python 3.12，以下命令在 macOS 的终端中运行。完整依赖文件记录 Apple Silicon 上的版本。首次运行需要访问 PyPI 和 Hugging Face，之后可复用本地数据与向量缓存。

```bash
git clone https://github.com/fernweh66/personalized-memory-retrieval.git
cd personalized-memory-retrieval
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check

python -m src.download
python -m src.inspect_data
python -m src.run_bm25
python -m src.run_baselines
python -m src.plot_baselines
python -m src.tune_rerank
python -m src.run_rerank
python -m src.plot_rerank
python -m unittest discover -s tests -v
```

如果只需运行 BM25，使用 `requirements-core.txt` 并执行到 `python -m src.run_bm25` 即可。绘图需要中文字体。首次下载会校验数据和模型文件；虚拟环境、原始数据、模型权重与向量缓存不随仓库分发。复跑会更新同名的结果文件。

**VS Code**　打开仓库根目录并选择虚拟环境。首次运行请先按上面的顺序准备数据与依赖。之后可通过“终端 → 运行任务”选择“CUPID 标签与 BM25”“CUPID 三组基线对比”或“CUPID 第四阶段重排序”。

## 代码与报告

| 内容 | 入口 | 说明 |
|---|---|---|
| 数据分析 | [dataset.py](src/dataset.py) | [数据结构和用户划分](reports/CUPID数据分析.md) |
| 标签及 BM25 | [relevance.py](src/relevance.py) · [bm25.py](src/bm25.py) | [标签核验](reports/phase2/标签核验.md) · [BM25 实验](reports/phase2/BM25实验报告.md) |
| 语义与时间检索 | [dense.py](src/dense.py) | [基线对比](reports/phase3/三种检索基线对比.md) |
| 上下文内时间重排 | [rerank.py](src/rerank.py) · [tune_rerank.py](src/tune_rerank.py) | [开发集选参](reports/phase4/dev_search.json) · [完整指标](reports/phase4/metrics.json) |
| 测试 | [tests](tests/) | 核对数据划分、标签隔离、排序与指标 |

## 数据与限制

数据来自 Kim 等的 [CUPID](https://arxiv.org/abs/2508.01674)（COLM 2025）。[官方数据集](https://huggingface.co/datasets/kixlab/CUPID)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。项目从原始测试集派生会话级二元标签、排序结果、统计图和中文案例概括，未修改原始文件。向量编码使用 [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)。

本实验按用户自定义开发集（50 人）和留出集（202 人），只在开发集选参。历史会话的场景与偏好标注同时匹配当前两项标注时记为正例。这些代理标签用于评估检索，不能直接代表最终回答质量。CUPID 的对话由模拟生成并经人工整理，位置分布与任务名复用可能影响成绩，尚未在真实用户历史上验证。

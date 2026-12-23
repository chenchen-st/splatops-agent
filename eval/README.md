# SplatOps v0.4.1 离线基线

[题集](benchmark_50.json) 和 [冻结报告](baseline_v04.json) 配套使用。开发时用 dev 选择参数，确定方案后再对照 test。两组共享同一份公开知识库，划分单位是问题。overall 直接按题合并，不能作为独立留出集。

| 用途 | dev | test | 合计 |
|---|---:|---:|---:|
| 单目标章节检索 | 10 | 15 | 25 |
| 期望空列表的拒答 | 4 | 6 | 10 |

另有 8 道路由题、7 道安全护栏题，独立回放。它们不进入检索指标。

## 复现

在仓库根目录使用 Python 3.12。常规测试只需核心依赖和 pytest。正式评测还需要安装 `pip install -e ".[embed]"`，并将 `FASTEMBED_CACHE_PATH` 指向已有的 FastEmbed 缓存根目录。脚本启用离线模式，找不到 `BAAI/bge-small-zh-v1.5` 权重时停止。

```powershell
.\.venv\Scripts\python.exe -m pytest -v -W error
.\.venv\Scripts\python.exe scripts/run_eval.py
.\.venv\Scripts\python.exe scripts/run_eval.py --output eval/replay.json
```

省略 `--output` 时只打印 Markdown。另存新文件可以保留原始基线。报告的 `metadata` 包含包版本、模型文件 SHA-256、题集和相关代码的 SHA-256（文本统一 LF 后计算）。比较前先检查题集与知识库指纹。

## 计分

- BM25 与 BGE 分别使用原始检索器的正分结果。混合检索直接调用当前服务的 RRF 与默认精排，沿用 0.28 阈值。三者使用同一批 22 个块。保留原始 Top-3 和重复位置。
- 正常题每题标注一个精确的文件名和二级标题。Recall@3 取命中比例。MRR@3 取首次命中名次倒数的平均值，未命中记 0。仅相关但不属于目标章节的结果不计分。
- 每题取实际返回数 n 和不同章节数 u，分别报告 u 的均值、唯一章节比例 u/n、同章节重复率 (n−u)/n，以及出现任何重复的题目比例。空结果的两个比例都记 0。所有指标先逐题计算再平均。
- 拒答准确率只看负例中返回空列表的比例。向量检索仅过滤非正分，没有独立的拒答阈值。
- 每种方法预热一次，每题测三次并取单次算术均值。耗时覆盖正常题与负例的完整 search 调用，排除启动、建索引、文件读写和工作流。不同机器和负载下耗时会变化。
- 工作流通过 TestClient 走实际诊断路由、LangGraph、临时 SQLite 和文件沙箱。固定查询对应的公开知识块，使用 FakeLLMClient 预置回复，`null` 模拟模型异常。每题要同时满足轨迹、HTTP 状态、证据、调用次数及相关文件或检查点检查才算通过。并发请求按状态码排序记录，失败修订的模拟调用计入 `fake_calls`，回滚后保留的调用数见 `llm_calls`。这部分衡量流程行为，不衡量真实模型的诊断质量。

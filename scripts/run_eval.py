"""冻结公开评测集上的 BM25、真实 BGE、现有混合检索与诊断工作流基线。"""

import argparse
import hashlib
import json
import os
import platform
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from splatops.eval.metrics import QueryResult, RankedHit, summarize_by_split
from splatops.eval.workflows import run_workflows
from splatops.rag.chunker import load_knowledge_dir
from splatops.rag.hybrid import FastEmbedder, HybridSearchService, SearchHit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BENCHMARK = ROOT / "eval" / "benchmark_50.json"
MODEL = "BAAI/bge-small-zh-v1.5"
K, REPEATS = 3, 3
LABELS = {"bm25": "BM25 Only", "vector": "Vector Only (BGE)", "hybrid": "Current Hybrid"}


def _metadata(embedder, chunks, service):
    # 计算规范化换行后的指纹，避免 Windows 与 Linux 检出方式造成差异。
    src = ROOT / "src" / "splatops"
    files = [
        BENCHMARK, Path(__file__).resolve(),
        *sorted((DATA / "knowledge_base").glob("*.md")),
        *sorted((DATA / "sample_runs").glob("gear_*.json")),
        *(src / name for name in (
            "rag/bm25.py", "rag/chunker.py", "rag/hybrid.py", "agent/diagnostic_graph.py",
            "agent/llm.py", "agent/harness.py", "domain/analyzer.py", "domain/models.py",
            "api/diagnostics.py", "repositories/database.py", "repositories/experiment_repo.py",
            "eval/metrics.py", "eval/workflows.py",
        )),
    ]
    fingerprints = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
        for p in files
    }
    # FastEmbed 的本地模型目录是可选元数据，只保存权重指纹，不记录本机路径。
    model_files = {}
    model_dir = getattr(getattr(embedder.model, "model", None), "_model_dir", None)
    if model_dir:
        for path in sorted(Path(model_dir).glob("*")):
            if path.suffix in {".onnx", ".json"}:
                with path.open("rb") as file:
                    model_files[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    packages = ("fastembed", "onnxruntime", "tokenizers", "numpy", "qdrant-client", "rank-bm25",
                "fastapi", "langgraph", "langgraph-checkpoint-sqlite", "pydantic", "sqlalchemy")
    return {
        "baseline": "v0.4.1", "model": MODEL, "model_sha256": model_files, "source_sha256": fingerprints,
        "python": platform.python_version(), "platform": platform.system(),
        "packages": {pkg: version(pkg) for pkg in packages},
        "chunks": len(chunks), "sections": len({(c.doc_name, c.section_title) for c in chunks}),
        "top_k": K, "qdrant": ":memory:", "hybrid_min_score": service.min_score,
        "timing": {"warmups_per_mode": 1, "calls_per_query": REPEATS, "unit": "ms",
                   "scope": "search only, arithmetic mean over all queries including refusals"},
        "workflow": {"llm": "FakeLLMClient", "search": "fixed public chunks", "max_retries": 2},
    }


def _ranked(result, mode, rank):
    if isinstance(result, SearchHit):
        return RankedHit(**result.model_dump(exclude={"content"}))
    chunk, score = result
    return RankedHit(chunk.chunk_id, chunk.doc_name, chunk.section_title, float(score),
                     bm25_rank=rank if mode == "bm25" else None,
                     vector_rank=rank if mode == "vector" else None)


def _measure(case, mode, search):
    # 不对同章节去重，也不取多次调用中的最优结果。
    elapsed = 0
    for i in range(REPEATS):
        start = perf_counter_ns()
        results = search(case["query"], top_k=K)
        elapsed += perf_counter_ns() - start
        if i == 0:
            hits = [_ranked(item, mode, rank) for rank, item in enumerate(results, 1)]
    gold = (case["doc_name"], case["section_title"]) if "doc_name" in case else None
    return QueryResult(case["id"], case["split"], case["query"], gold, hits, elapsed / REPEATS / 1e6)


def evaluate():
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    questions = benchmark["retrieval"] + benchmark["refusal"]
    chunks = load_knowledge_dir(DATA / "knowledge_base")
    embedder = FastEmbedder(MODEL)
    try:
        service = HybridSearchService(chunks, embedder=embedder, qdrant_location=":memory:")
    except (ImportError, OSError, ValueError, RuntimeError) as err:
        raise SystemExit(f"无法建立真实 {MODEL} 索引，请检查 embed 可选依赖与 FASTEMBED_CACHE_PATH。{err}") from err

    retrieval = {}
    with closing(service):
        metadata = _metadata(embedder, chunks, service)
        for mode, search in (("bm25", service.bm25.search), ("vector", service.vector.search),
                             ("hybrid", service.search)):
            search("3DGS", top_k=K)
            rows = [_measure(case, mode, search) for case in questions]
            retrieval[mode] = {"label": LABELS[mode], "summary": summarize_by_split(rows, K),
                               "cases": [asdict(r) for r in rows]}
    workflow = run_workflows(benchmark["workflow"], DATA)
    return {"metadata": metadata, "retrieval": retrieval, "workflow": workflow}


def print_tables(report):
    print(f"## 检索基线（{MODEL}，Top-{K}）\n")
    print("| 分组 | 方法 | Recall@3 | MRR@3 | 唯一章节均值 | 重复位置占比 | 含重复题占比 | 拒答准确率 | 均耗时 ms |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("dev", "test", "overall"):
        for mode in report["retrieval"].values():
            s = mode["summary"][split]
            print(f"| {split} | {mode['label']} | {s['recall_at_k']:.2%} | {s['mrr_at_k']:.4f} | "
                  f"{s['mean_unique_sections']:.2f} | {s['section_duplication_rate']:.2%} | "
                  f"{s['queries_with_duplicates_rate']:.2%} | {s['refusal_accuracy']:.2%} | "
                  f"{s['mean_latency_ms']:.3f} |")
    print("\n## Agent 工作流（固定证据与 FakeLLMClient）\n")
    for key, title in (("route_accuracy", "路由正确率"), ("safety_interception_rate", "安全拦截率")):
        s = report["workflow"]["summary"][key]
        print(f"- {title} {s['passed']}/{s['total']}（{s['rate']:.2%}）")
    print("\n| 编号 | 场景 | HTTP 状态码 | 判定 |\n|---|---|---|---|")
    for case in report["workflow"]["cases"]:
        codes = " → ".join(map(str, case["actual"]["http_codes"]))
        verdict = "通过" if case["passed"] else "失败 " + ", ".join(k for k, v in case["checks"].items() if not v)
        print(f"| {case['id']} | {case['name']} | {codes} | {verdict} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="完整 JSON 报告路径，省略时只打印 Markdown")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    report = evaluate()
    print_tables(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
    if not all(case["passed"] for case in report["workflow"]["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

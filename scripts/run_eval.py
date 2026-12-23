"""在冻结题集上评测五种检索配置，开发集选阈值必须单独运行。"""

import argparse
import hashlib
import json
import os
import platform
import sys
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from splatops.eval.metrics import QueryResult, RankedHit, select_dev_threshold, summarize_by_split
from splatops.eval.workflows import run_workflows
from splatops.rag.chunker import load_knowledge_dir
from splatops.rag.hybrid import (
    CROSS_ENCODER_MIN_SCORE, FastCrossEncoderReranker, FastEmbedder, HybridSearchService, SearchHit,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BENCHMARK = ROOT / "eval" / "benchmark_50.json"
BASELINE = ROOT / "eval" / "baseline_v04.json"
MODEL = "BAAI/bge-small-zh-v1.5"
K, REPEATS = 3, 3
LABELS = {
    "bm25": "BM25 Only", "vector": "Vector Only (BGE)", "hybrid": "Hybrid Baseline",
    "dedup": "Hybrid + Dedup", "cross_encoder": "Hybrid + Dedup + Cross-Encoder",
}
FOCUS = ("R01", "N03", "N04")


def _model_files(adapter):
    files = {}
    model_dir = getattr(getattr(adapter.model, "model", None), "_model_dir", None)
    if model_dir:
        for path in sorted(Path(model_dir).rglob("*")):
            if path.suffix in {".onnx", ".json"}:
                with path.open("rb") as file:
                    files[path.relative_to(model_dir).as_posix()] = hashlib.file_digest(file, "sha256").hexdigest()
    return files


def _metadata(embedder, chunks, service, encoder):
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
    packages = ("fastembed", "onnxruntime", "tokenizers", "numpy", "qdrant-client", "rank-bm25",
                "fastapi", "langgraph", "langgraph-checkpoint-sqlite", "pydantic", "sqlalchemy")
    return {
        "baseline": "v0.4.1", "model": MODEL, "model_sha256": _model_files(embedder), "source_sha256": fingerprints,
        "cross_encoder": {
            "model": encoder.model_name, "model_sha256": _model_files(encoder),
            "score": "sigmoid(raw logit), not calibrated probability",
            "min_score": CROSS_ENCODER_MIN_SCORE, "selected_on": "dev", "retrieval": 10, "refusal": 4,
            "rule": "maximize (Recall@3 + refusal_accuracy)/2, then recall, then interval width, use midpoint",
        },
        "hybrid_order": ["BM25@10 + BGE@10", "RRF", "rerank all", "sort", "optional section dedup",
                         "score >= min_score", "top_k"],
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


def _gold(case):
    return (case["doc_name"], case["section_title"]) if "doc_name" in case else None


def calibrate_dev():
    """只读取 dev 题进入打分路径，不加载冻结报告，不运行 test 或工作流。"""
    data = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    dev = [q for group in ("retrieval", "refusal") for q in data[group] if q["split"] == "dev"]
    if len(dev) != 14 or sum(_gold(q) is not None for q in dev) != 10:
        raise ValueError("dev 应为 10 道检索题和 4 道拒答题")
    chunks = load_knowledge_dir(DATA / "knowledge_base")
    rows = []
    with closing(HybridSearchService(chunks, FastEmbedder(MODEL), reranker=FastCrossEncoderReranker(),
                                     deduplicate_sections=True, min_score=0.0)) as service:
        for case in dev:
            results = service.search(case["query"], top_k=K)
            hits = [_ranked(h, "cross_encoder", i) for i, h in enumerate(results, 1)]
            rows.append(QueryResult(case["id"], case["split"], case["query"], _gold(case), hits, 0.0))
    return select_dev_threshold(rows, K)


def _measure(case, mode, search):
    # 固定采用首次的原始返回顺序，重复调用只用于计时。
    elapsed = 0
    for i in range(REPEATS):
        start = perf_counter_ns()
        results = search(case["query"], top_k=K)
        elapsed += perf_counter_ns() - start
        if i == 0:
            hits = [_ranked(item, mode, rank) for rank, item in enumerate(results, 1)]
    return QueryResult(case["id"], case["split"], case["query"], _gold(case), hits, elapsed / REPEATS / 1e6)


def _check_baseline(retrieval, metadata):
    frozen = json.loads(BASELINE.read_text(encoding="utf-8"))
    if metadata["source_sha256"]["eval/benchmark_50.json"] != frozen["metadata"]["source_sha256"]["eval/benchmark_50.json"]:
        raise ValueError("题集指纹与冻结基线不一致")
    for mode in ("bm25", "vector", "hybrid"):
        old, new = frozen["retrieval"][mode], retrieval[mode]
        for split, scores in old["summary"].items():
            for key, value in scores.items():
                if key != "mean_latency_ms" and value != new["summary"][split][key]:
                    raise ValueError(f"未复现冻结指标 {mode}/{split}/{key}")
        for a, b in zip(old["cases"], new["cases"], strict=True):
            if a["id"] != b["id"] or [h["chunk_id"] for h in a["hits"]] != [h["chunk_id"] for h in b["hits"]]:
                raise ValueError(f"未复现冻结排名 {mode}/{a['id']}")
    return {"metrics_except_latency": True, "ordered_chunk_ids": True, "queries_per_mode": 35,
            "modes": ["bm25", "vector", "hybrid"], "baseline_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest()}


def _focus(service, questions, rows):
    details = {}
    for case, row in zip(questions, rows, strict=True):
        if row.split != "dev" or row.id not in FOCUS:
            continue
        # 在计时之外检查门槛前得分，包括排在 Top-3 以外的目标章节。
        ranked = service.rank_candidates(case["query"])
        target = next(({"rank": i, "score": h.score} for i, h in enumerate(ranked, 1)
                       if (h.doc_name, h.section_title) == row.expected), None)
        details[row.id] = {
            "query": row.query, "target": target, "returned_count": len(row.hits),
            "before_filter": [h.model_dump(exclude={"content"}) for h in ranked[:K]],
        }
    return details


def evaluate():
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    questions = benchmark["retrieval"] + benchmark["refusal"]
    chunks = load_knowledge_dir(DATA / "knowledge_base")
    embedder = FastEmbedder(MODEL)
    encoder = FastCrossEncoderReranker()
    retrieval = {}
    with closing(HybridSearchService(chunks, embedder, deduplicate_sections=False)) as service:
        metadata = _metadata(embedder, chunks, service, encoder)
        # 三种混合配置复用同一个候选索引，完整评测只读已锁定的阈值。
        for mode in LABELS:
            service.deduplicate_sections = mode in ("dedup", "cross_encoder")
            service.reranker = encoder if mode == "cross_encoder" else None
            service.min_score = CROSS_ENCODER_MIN_SCORE if mode == "cross_encoder" else metadata["hybrid_min_score"]
            search = {"bm25": service.bm25.search, "vector": service.vector.search}.get(mode, service.search)
            search("3DGS", top_k=K)
            rows = []
            for i, case in enumerate(questions, 1):
                rows.append(_measure(case, mode, search))
                if mode == "cross_encoder" and i % 5 == 0:
                    print(f"Cross-Encoder {i}/{len(questions)}", file=sys.stderr, flush=True)
            result = {"label": LABELS[mode], "summary": summarize_by_split(rows, K),
                      "cases": [asdict(r) for r in rows]}
            if mode not in ("bm25", "vector"):
                result.update(min_score=service.min_score, deduplicate_sections=service.deduplicate_sections,
                              dev_focus=_focus(service, questions, rows))
            retrieval[mode] = result
            if mode == "hybrid":
                metadata["baseline_check"] = _check_baseline(retrieval, metadata)
    workflow = run_workflows(benchmark["workflow"], DATA)
    return {"metadata": metadata, "retrieval": retrieval, "workflow": workflow}


def print_tables(report):
    print(f"## 检索消融（{MODEL}，Top-{K}）\n")
    print(f"三条基线的非耗时指标与逐题排名均已复现。Cross-Encoder 使用 sigmoid(logit)，dev 阈值 {CROSS_ENCODER_MIN_SCORE}。\n")
    print("| 分组 | 方法 | Recall@3 | MRR@3 | 唯一章节均值 | 重复位置占比 | 含重复题占比 | 拒答准确率 | 均耗时 ms |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("dev", "test", "overall"):
        for mode in report["retrieval"].values():
            s = mode["summary"][split]
            print(f"| {split} | {mode['label']} | {s['recall_at_k']:.2%} | {s['mrr_at_k']:.4f} | "
                  f"{s['mean_unique_sections']:.2f} | {s['section_duplication_rate']:.2%} | "
                  f"{s['queries_with_duplicates_rate']:.2%} | {s['refusal_accuracy']:.2%} | "
                  f"{s['mean_latency_ms']:.3f} |")
    print("\n## Dev 案例（门槛前名次和分数，最右列为实际返回条数）")
    for qid in FOCUS:
        modes = [m for m in report["retrieval"].values() if "dev_focus" in m]
        print(f"\n### {qid} {modes[0]['dev_focus'][qid]['query']}\n")
        print("| 方法 | 第一名 | 第一名得分 | 目标章节名次及分数 | 返回条数 |\n|---|---|---:|---|---:|")
        for mode in modes:
            detail = mode["dev_focus"][qid]
            first = detail["before_filter"][0] if detail["before_filter"] else None
            target = detail["target"]
            rank = f"#{target['rank']} / {target['score']:.6f}" if target else "—"
            title, score = (first["section_title"], f"{first['score']:.6f}") if first else ("—", "—")
            print(f"| {mode['label']} | {title} | {score} | {rank} | {detail['returned_count']} |")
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
    parser.add_argument("--calibrate-dev", action="store_true", help="仅用 dev 复核阈值，不更改配置")
    args = parser.parse_args()
    if args.output and any(args.output.resolve() == path.resolve() or
                           (args.output.exists() and args.output.samefile(path)) for path in (BENCHMARK, BASELINE)):
        parser.error("禁止覆盖冻结题集或基线")
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    try:
        report = calibrate_dev() if args.calibrate_dev else evaluate()
    except (ImportError, OSError) as err:
        raise SystemExit(f"请检查 embed 可选依赖、两份模型缓存及 FASTEMBED_CACHE_PATH。{err}") from err
    if args.calibrate_dev:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_tables(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                               encoding="utf-8")
    if not args.calibrate_dev and not all(case["passed"] for case in report["workflow"]["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

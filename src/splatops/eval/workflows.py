"""用固定证据与 FakeLLMClient 回放真实诊断路由、检查点和文件操作。"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from splatops.agent.diagnostic_graph import build_diagnostic_graph
from splatops.agent.harness import SqliteCheckpointerStore, safe_report_path
from splatops.agent.llm import FakeLLMClient
from splatops.api.diagnostics import router
from splatops.domain.analyzer import load_experiment
from splatops.rag.chunker import load_knowledge_dir
from splatops.rag.hybrid import SearchHit
from splatops.repositories.experiment_repo import ExperimentRepository


class ReplaySearch:
    """只控制工作流的命中与未命中，不参与检索计分。"""

    def __init__(self, steps, chunks):
        self.lookup = {s["query"]: s["chunk_id"] for s in steps}
        self.chunks = chunks
        self.queries = []

    def search(self, query: str, top_k: int = 3) -> list[SearchHit]:
        self.queries.append(query)
        key = self.lookup.get(query)
        if key is None:
            return []
        return [SearchHit(**self.chunks[key].model_dump(), score=1.0)][:top_k]


def _fake_llm(replies):
    scripted = iter(replies)

    def reply(system, user):
        text = next(scripted, "")  # 额外调用由调用数检查判错，不中断后续评测。
        if text is None:
            raise RuntimeError("模拟修订模型不可用")
        return text

    return FakeLLMClient(reply)


def _double_click(client, url, reviews):
    ready = Barrier(2, timeout=10)

    def post(review):
        ready.wait()
        return client.post(url, json=review)

    with ThreadPoolExecutor(max_workers=2) as pool:
        # 两个请求谁先获得锁不影响判定。
        return sorted(pool.map(post, reviews), key=lambda r: r.status_code)


def _same_approval(before, after):
    return (
        before.next == after.next == ("approve_export",)
        and before.values == after.values
        and len(before.interrupts) == len(after.interrupts) == 1
        and before.interrupts[0].value == after.interrupts[0].value
    )


def _run_case(case, client, repo, saver, chunks, root):
    reports = root / "state" / "reports"
    if name := case.get("existing_file"):
        safe_report_path(reports, name).write_bytes(b"original")
    original = {p: p.read_bytes() for p in root.rglob("*.md")}
    search = ReplaySearch(case["search"], chunks)
    llm = _fake_llm(case["replies"])
    graph = build_diagnostic_graph(repo, search, llm, checkpointer=saver, reports_dir=reports)
    client.app.state.diagnostic_graph = graph
    thread = case["id"]
    config = {"configurable": {"thread_id": thread}}
    url = f"/diagnostics/{thread}/approve"
    inputs = {k: case[k] for k in ("baseline_id", "current_id")}
    response = client.post("/diagnostics/run", json={**inputs, "thread_id": thread})
    response.raise_for_status()
    result = response.json()
    codes = [response.status_code]
    checks = {"no_premature_export": set(root.rglob("*.md")) == original.keys()}

    def accept_response(reply):
        nonlocal result
        codes.append(reply.status_code)
        if reply.status_code == 200:
            result = reply.json()

    if case.get("concurrent"):
        for reply in _double_click(client, url, case["reviews"]):
            accept_response(reply)
    else:
        for review in case["reviews"]:
            before = graph.get_state(config)
            reply = client.post(url, json=review)
            accept_response(reply)
            if reply.status_code >= 400:
                checks["approval_restored"] = _same_approval(before, graph.get_state(config))
                checks["no_write_on_error"] = {p: p.read_bytes() for p in root.rglob("*.md")} == original

    snapshot = graph.get_state(config)
    state = snapshot.values
    hits = state["hits"]
    sources = [f"[{h.doc_name} § {h.section_title}]" for h in hits]
    pending = result["export_status"] == "pending"
    checks.update(
        queries=search.queries == [step["query"] for step in case["search"]],
        calls=llm.call_count == len(case["replies"]),
        tokens=result["total_tokens"] == 0,
        approval=result["awaiting_approval"] == pending == bool(snapshot.interrupts),
        proposal=result["approval_proposal"] == (snapshot.interrupts[0].value if snapshot.interrupts else None),
        state_matches_response=all(state[k] == result[k] for k in ("trace", "report", "status", "citations")),
        citations=result["citations"] == sources and all(s in result["report"] for s in sources),
        originals_intact=all(p.exists() and p.read_bytes() == data for p, data in original.items()),
    )
    if sources:
        # 修订报错会多一次未计入检查点的调用，此时核查原报告所用的提示。
        prompt = llm.prompts[result["llm_calls"] - 1][1] if result["llm_calls"] else ""
        checks["grounded_prompt"] = all(h.content in prompt for h in hits)
    if result["status"] == "needs_review":
        checks["review_notice"] = (
            bool(sources) and "人工复核" in result["report"] and result["report"].endswith(sources[0])
        )
    if result["status"] == "insufficient_knowledge":
        checks["honest_refusal"] = "未收录" in result["report"] and all(q in result["report"] for q in search.queries)
    if result["revision_count"]:
        prompt = llm.prompts[-1][1]
        checks["feedback"] = search.queries[-1] in prompt and case["replies"][0] in prompt
        checks["new_report"] = bool(hits) and result["report"] == case["replies"][-1]
    created = set(root.rglob("*.md")) - original.keys()
    if result["export_status"] == "exported":
        target = Path(result["exported_path"])
        checks["files"] = (
            created == {target} and target.parent == reports
            and result["report"] in target.read_text(encoding="utf-8")
        )
    else:
        checks["files"] = not created and result["exported_path"] is None

    actual = {k: result[k] for k in ("trace", "status", "export_status", "llm_calls", "revision_count")}
    actual.update(http_codes=codes, evidence=hits[0].chunk_id if hits else None,
                  fake_calls=llm.call_count, queries=search.queries, files_created=len(created),
                  total_tokens=result["total_tokens"], citations=result["citations"])
    checks.update({k: actual[k] == v for k, v in case["expected"].items()})
    return {"actual": actual, "checks": checks, "passed": all(checks.values())}


def run_workflows(cases: list[dict], data_dir: Path) -> dict:
    """仅挂载原诊断 API，不启动生产 lifespan、向量模型或外部服务。"""
    app = FastAPI()
    app.include_router(router)
    app.state.approval_lock = Lock()
    chunks = {c.chunk_id: c for c in load_knowledge_dir(data_dir / "knowledge_base")}
    rows = []
    with TemporaryDirectory(prefix="splatops-eval-") as tmp:
        root = Path(tmp).resolve()
        with (
            closing(ExperimentRepository(f"sqlite:///{root / 'runs.db'}")) as repo,
            SqliteCheckpointerStore(root / "checkpoints.db") as store,
            TestClient(app) as client,
        ):
            app.state.repo = repo
            for path in sorted((data_dir / "sample_runs").glob("gear_*.json")):
                repo.save_experiment(load_experiment(path))
            for i, case in enumerate(cases):
                row = {k: case[k] for k in ("id", "group", "name", "expected")}
                row.update(_run_case(case, client, repo, store.saver, chunks, root / str(i)))
                rows.append(row)

    summary = {}
    for group, metric in (("route", "route_accuracy"), ("safety", "safety_interception_rate")):
        subset = [r for r in rows if r["group"] == group]
        passed = sum(r["passed"] for r in subset)
        summary[metric] = {"passed": passed, "total": len(subset), "rate": passed / len(subset) if subset else 0.0}
    return {"summary": summary, "cases": rows}

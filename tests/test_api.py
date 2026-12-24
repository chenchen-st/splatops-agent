import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

from splatops.agent.llm import FakeLLMClient
from splatops.api.app import create_app
from splatops.rag.hybrid import HashEmbedder


SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample_runs"
BASELINE = "gear_baseline_v1"
SPECULAR = "gear_specular_v2"


def sample(exp_id: str) -> dict:
    return json.loads((SAMPLE_DIR / f"{exp_id}.json").read_text(encoding="utf-8"))


@pytest.fixture
def database_url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'data' / 'runtime' / 'test.db'}"


def api_client(database_url: str, tmp_path: Path, qdrant_location: Path | str = ":memory:", llm=None) -> TestClient:
    app = create_app(
        database_url,
        knowledge_dir=SAMPLE_DIR.parent / "knowledge_base",
        qdrant_location=qdrant_location,
        embedder=HashEmbedder(),
        llm=llm, redis_url="",
        checkpoints_path=tmp_path / "checkpoints.db",
        reports_dir=tmp_path / "reports",
    )
    return TestClient(app)


@pytest.fixture
def client(database_url, tmp_path):
    with api_client(database_url, tmp_path) as client:
        yield client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_save_list_filter_and_get_experiment(client):
    baseline = sample(BASELINE)
    other = sample(SPECULAR)
    other["scene"] = "second_scene"
    for run in (baseline, other):
        response = client.post("/experiments", json=run)
        assert response.status_code == 200
        assert response.json() == {"exp_id": run["exp_id"]}

    assert client.get("/experiments").json() == [baseline, other]
    assert client.get("/experiments", params={"scene": other["scene"]}).json() == [other]
    response = client.get(f"/experiments/{BASELINE}")
    assert response.status_code == 200
    assert response.json() == baseline
    assert client.get("/experiments/missing").status_code == 404


def test_invalid_experiment_returns_422(client):
    invalid = sample(BASELINE)
    invalid["summary"]["psnr"] = "invalid"
    response = client.post("/experiments", json=invalid)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "summary", "psnr"]
    assert client.get("/experiments").json() == []


def test_summary_projects_columns_filters_and_preserves_full_view(client):
    baseline, other = sample(BASELINE), sample(SPECULAR)
    other["scene"] = "second_scene"
    for run in (other, baseline):
        assert client.post("/experiments", json=run).status_code == 200
    assert client.get("/experiments").json() == client.get("/experiments?view=full").json() == [baseline, other]
    assert client.get("/experiments?view=unknown").status_code == 422

    queries = []

    @event.listens_for(client.app.state.repo.engine, "before_cursor_execute")
    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        queries.append(statement.lower())

    response = client.get("/experiments?view=summary")
    assert response.status_code == 200
    items = response.json()
    assert [row["exp_id"] for row in items] == [BASELINE, SPECULAR]
    assert client.get("/experiments?view=summary&scene=second_scene").json() == [items[1]]
    for item, run in zip(items, [baseline, other], strict=True):
        assert datetime.fromisoformat(item.pop("created_at"))
        assert item == {"exp_id": run["exp_id"], "scene": run["scene"], **run["summary"]}
    assert queries and all("payload_json" not in sql for sql in queries)


def test_read_only_preview_then_diagnose_reuses_api_cache(database_url, tmp_path):
    llm = FakeLLMClient(["复核高光。[01_photometric_and_view_artifacts.md § 高反光金属表面浮尘与局部视角 PSNR 暴跌]"])
    with api_client(database_url, tmp_path, llm=llm) as client:
        for exp_id in (BASELINE, SPECULAR):
            assert client.post("/experiments", json=sample(exp_id)).status_code == 200
        inputs = {"baseline_id": BASELINE, "current_id": SPECULAR}
        preview = client.post("/comparisons?persist=false", json=inputs)
        assert preview.status_code == 200 and preview.json()["has_anomaly"]
        assert client.get("/comparisons").json() == []

        response = client.get("/knowledge/search", params={"query": "局部视角 PSNR 暴跌 sh_degree"})
        assert response.status_code == 200 and response.json()
        assert client.get("/knowledge/cache/stats").json()["misses"] == 1
        diagnosis = client.post("/diagnostics/run", json=inputs)
        assert diagnosis.status_code == 200 and diagnosis.json()["status"] == "diagnosed"
        assert "retrieve_rag" in diagnosis.json()["trace"]
        assert client.get("/comparisons").json() == [preview.json()]
        assert client.get("/knowledge/cache/stats").json() == {
            "backend": "memory", "kb_version": 0, "hits": 1, "misses": 1,
            "empty_hits": 0, "fallbacks": 0, "hit_rate": 0.5,
        }


def test_comparisons_persist_and_filter(database_url, tmp_path):
    with api_client(database_url, tmp_path) as client:
        for exp_id in (BASELINE, SPECULAR):
            assert client.post("/experiments", json=sample(exp_id)).status_code == 200
        same = client.post("/comparisons", json={"baseline_id": BASELINE, "current_id": BASELINE})
        assert same.status_code == 200
        normal = same.json()
        assert normal["has_anomaly"] is False
        assert len(normal["worst_regressions"]) == 3

        response = client.post("/comparisons", json={
            "baseline_id": BASELINE, "current_id": SPECULAR, "top_k": 1,
        })
        assert response.status_code == 200
        anomaly = response.json()
        assert anomaly["has_anomaly"] is True
        assert anomaly["avg_psnr_diff"] == -0.85
        assert [view["view_id"] for view in anomaly["worst_regressions"]] == ["view_04"]

    with api_client(database_url, tmp_path) as reopened:
        assert reopened.get("/comparisons").json() == [anomaly, normal]
        assert reopened.get("/comparisons", params={"only_anomalies": "true"}).json() == [anomaly]


@pytest.mark.parametrize("missing_field", ["baseline_id", "current_id"])
def test_comparison_reports_missing_experiment(client, missing_field):
    assert client.post("/experiments", json=sample(BASELINE)).status_code == 200
    payload = {"baseline_id": BASELINE, "current_id": BASELINE}
    payload[missing_field] = "missing_exp"
    response = client.post("/comparisons", json=payload)
    assert response.status_code == 404
    assert "missing_exp" in response.json()["detail"]
    assert client.get("/comparisons").json() == []


def test_upload_experiment_and_fetch(client):
    content = (SAMPLE_DIR / f"{BASELINE}.json").read_bytes()
    response = client.post("/experiments/upload", files={"file": ("run.json", content, "application/json")})
    expected = sample(BASELINE)
    assert response.status_code == 200
    assert response.json() == {"exp_id": BASELINE, "scene": expected["scene"]}
    stored = client.get(f"/experiments/{BASELINE}")
    assert stored.status_code == 200
    assert stored.json() == expected


@pytest.mark.parametrize("content", [b'{"scene":"\xff"}', b'{"exp_id":', b'{"psnr":NaN}'])
def test_upload_invalid_utf8_or_json(client, content):
    response = client.post("/experiments/upload", files={"file": ("run.json", content, "application/json")})
    assert response.status_code == 400
    assert response.json()["detail"] == "上传文件不是合法的 UTF-8 JSON"


def test_upload_invalid_experiment(client):
    run = sample(BASELINE)
    run["summary"]["psnr"] = "bad"
    files = {"file": ("run.json", json.dumps(run), "application/json")}
    response = client.post("/experiments/upload", files=files)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["summary", "psnr"]
    assert client.get("/experiments").json() == []


def test_import_sample_runs(database_url, tmp_path):
    script = SAMPLE_DIR.parents[1] / "scripts" / "import_runs.py"
    command = [
        sys.executable, "-X", "utf8", str(script),
        "--input-dir", str(SAMPLE_DIR), "--database-url", database_url,
    ]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=True)
    assert "成功 3" in result.stdout and "失败 0" in result.stdout
    with api_client(database_url, tmp_path) as client:
        stored = client.get("/experiments").json()
    assert {run["exp_id"] for run in stored} == {BASELINE, SPECULAR, "gear_colmap_drift_v3"}


def test_search_knowledge_runbook(client):
    params = {"query": "COLMAP 位姿漂移 重影", "top_k": 1}
    response = client.get("/knowledge/search", params=params)
    assert response.status_code == 200
    hit, = response.json()
    assert hit["doc_name"] == "02_geometry_colmap_and_training_stability.md"
    assert "COLMAP 位姿漂移" in hit["section_title"]
    assert hit["chunk_id"] and hit["content"]
    assert hit["score"] > 0
    assert hit["bm25_rank"] == hit["vector_rank"] == 1


@pytest.mark.parametrize("params", [
    {"query": "明天杭州天气怎么样"},
    {"query": "  "},
    {"query": "COLMAP", "top_k": 0},
    {"query": "COLMAP", "top_k": -1},
])
def test_search_knowledge_empty_results(client, params):
    response = client.get("/knowledge/search", params=params)
    assert response.status_code == 200
    assert response.json() == []


def test_upload_knowledge_persists_after_restart(database_url, tmp_path):
    location = tmp_path / "qdrant"
    params = {"query": "校准参数 calibration_probe", "top_k": 1}
    content = "## 相机校准\n校准参数 calibration_probe".encode("utf-8")
    with api_client(database_url, tmp_path, location) as client:
        response = client.post("/knowledge/upload", files={"file": ("notes.md", content)})
        assert response.status_code == 200
        assert response.json() == {"doc_name": "notes.md", "chunks_indexed": 1}
        hit, = client.get("/knowledge/search", params=params).json()
        assert hit["doc_name"] == "notes.md"
        assert hit["section_title"] == "相机校准"
        assert hit["bm25_rank"] == hit["vector_rank"] == 1

    with api_client(database_url, tmp_path, location) as reopened:
        stored, = reopened.get("/knowledge/search", params=params).json()
        assert stored["chunk_id"] == hit["chunk_id"]
        assert stored["bm25_rank"] == stored["vector_rank"] == 1


def test_upload_knowledge_accepts_uppercase_text_with_bom(client):
    files = {"file": ("notes.TXT", "相机校准 calibration_probe".encode("utf-8-sig"))}
    response = client.post("/knowledge/upload", files=files)
    assert response.status_code == 200
    assert response.json() == {"doc_name": "notes.TXT", "chunks_indexed": 1}


def test_upload_invalidates_negative_and_positive_entries(client):
    params = {"query": "cache_version_probe", "top_k": 1}
    for _ in range(2):
        assert client.get("/knowledge/search", params=params).json() == []
    for version in (1, 2):
        content = f"## cache_version_probe\ncache_version_probe 第 {version} 版".encode()
        uploaded = client.post("/knowledge/upload", files={"file": ("notes.md", content)})
        assert uploaded.status_code == 200
        item, = client.get("/knowledge/search", params=params).json()
        assert item["doc_name"] == "notes.md" and f"第 {version} 版" in item["content"]
        stats = client.get("/knowledge/cache/stats").json()
        assert stats["kb_version"] == version and stats["misses"] == version + 1
        assert stats["empty_hits"] == stats["hits"] == 1


@pytest.mark.parametrize(("name", "content"), [
    ("image.png", b"valid text"),
    ("bad.md", b"\xff"),
    ("empty.md", b""),
    ("blank.txt", b"  \n\t"),
])
def test_upload_knowledge_rejects_invalid_files(client, name, content):
    response = client.post("/knowledge/upload", files={"file": (name, content)})
    assert response.status_code == 400

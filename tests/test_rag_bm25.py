import re
from collections import defaultdict
from pathlib import Path

import pytest

from splatops.rag.bm25 import BM25Retriever, tokenize_text
from splatops.rag.chunker import chunk_markdown, load_knowledge_dir


KB_DIR = Path(__file__).resolve().parents[1] / "data" / "knowledge_base"
PHOTOMETRIC = "01_photometric_and_view_artifacts.md"
GEOMETRY = "02_geometry_colmap_and_training_stability.md"
DEPLOYMENT = "03_vram_and_edge_deployment.md"
BLOCKS = ["指标指纹", "根因机理", "排查与调参 SOP（含副作用权衡）", "修复验证标准"]


@pytest.fixture(scope="module")
def chunks():
    return load_knowledge_dir(KB_DIR)


def test_runbook_sources_and_overlap(chunks):
    sections = {}
    for name, count in [(PHOTOMETRIC, 5), (GEOMETRY, 5), (DEPLOYMENT, 4)]:
        text = (KB_DIR / name).read_text(encoding="utf-8")
        entries = text.split("\n## ")[1:]
        assert len(entries) == count
        for entry in entries:
            title, body = entry.split("\n", 1)
            blocks = re.split(r"(?m)^\*\*(.+?)\*\*$", body)
            assert blocks[1::2] == BLOCKS
            assert all(block.strip() for block in blocks[2::2])
            sections[name, title] = body.strip()

    grouped = defaultdict(list)
    for chunk in chunks:
        assert chunk.chunk_id and 0 < len(chunk.content) <= 500
        grouped[chunk.doc_name, chunk.section_title].append(chunk.content)
    assert list(grouped) == list(sections)
    assert len(grouped) == 14
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks) > 14

    for key, parts in grouped.items():
        for previous, current in zip(parts, parts[1:]):
            assert len(previous) == 500
            assert previous[-80:] == current[:80]
        assert parts[0] + "".join(part[80:] for part in parts[1:]) == sections[key]


def test_custom_window_stops_at_exact_boundary():
    parts = chunk_markdown("## 标题\nabcdefghijk\n## 标题\nxyz", "a.md", 5, 2)
    assert [part.content for part in parts] == ["abcde", "defgh", "ghijk", "xyz"]
    assert len({part.chunk_id for part in parts}) == 4
    with pytest.raises(ValueError):
        chunk_markdown("## 标题\n内容", "a.md", max_chars=5, overlap=5)


def test_code_example_and_subheading_stay_in_their_section():
    body = "### 命令\n```bash\n## 示例注释\n```"
    parts = chunk_markdown(f"# 手册\n## 排查\n{body}", "a.md")
    assert [(part.section_title, part.content) for part in parts] == [("排查", body)]


def test_mixed_tokens():
    assert tokenize_text("3DGS SH_degree，位姿漂移 LPIPS 云") == [
        "3dgs", "sh_degree", "位姿", "姿漂", "漂移", "lpips", "云",
    ]


@pytest.fixture(scope="module")
def retriever(chunks):
    return BM25Retriever(chunks)


@pytest.mark.parametrize(
    "query, doc_name, title_fragment",
    [
        ("densify_grad_threshold sh_degree", PHOTOMETRIC, "高反光金属"),
        ("COLMAP 位姿漂移 重影", GEOMETRY, "COLMAP 位姿漂移"),
        ("peak_vram_mb 显存溢出 OOM", DEPLOYMENT, "显存溢出 OOM"),
    ],
)
def test_relevant_section_ranks_first(retriever, query, doc_name, title_fragment):
    results = retriever.search(query)
    first, _ = results[0]
    assert first.doc_name == doc_name
    assert title_fragment in first.section_title
    scores = [score for _, score in results]
    assert all(score > 0 for score in scores)
    assert scores == sorted(scores, reverse=True)
    assert retriever.search(query, top_k=1) == results[:1]


def test_no_matching_terms(retriever):
    assert retriever.search("明天杭州天气怎么样") == []
    assert BM25Retriever([]).search("COLMAP") == []

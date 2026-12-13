import re
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel


class KnowledgeChunk(BaseModel):
    chunk_id: str
    doc_name: str
    section_title: str
    content: str


def _sections(text: str, doc_name: str) -> Iterator[tuple[str, str]]:
    """仅用二级标题分节，保留节内的小标题和代码示例。"""
    title = ""
    lines = []
    fence = ""
    for line in text.splitlines(keepends=True):
        if fence:
            marker = line.strip()
            if marker.startswith(fence) and not marker.strip(fence[0]):
                fence = ""
        elif opening := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            fence = opening.group(1)
        elif heading := re.match(r"^ {0,3}##[ \t]+(\S.*)", line):
            if title:
                yield title, "".join(lines).strip()
            title = heading.group(1).strip()
            lines = []
            continue
        lines.append(line)
    if title:
        yield title, "".join(lines).strip()
    elif body := text.strip():
        yield doc_name, body


def chunk_markdown(
    text: str, doc_name: str, max_chars: int = 500, overlap: int = 80
) -> list[KnowledgeChunk]:
    if not 0 <= overlap < max_chars:
        raise ValueError("切块参数必须满足 0 <= overlap < max_chars")

    chunks = []
    for number, (title, body) in enumerate(_sections(text, doc_name), start=1):
        for start in range(0, len(body), max_chars - overlap):
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{doc_name}:{number}:{start}",
                    doc_name=doc_name,
                    section_title=title,
                    content=body[start : start + max_chars],
                )
            )
            if start + max_chars >= len(body):
                break
    return chunks


def load_knowledge_dir(
    kb_dir: Path, max_chars: int = 500, overlap: int = 80
) -> list[KnowledgeChunk]:
    chunks = []
    for path in sorted(kb_dir.glob("*.md"), key=lambda path: path.name):
        if path.is_file():
            text = path.read_text(encoding="utf-8-sig")
            chunks.extend(chunk_markdown(text, path.name, max_chars, overlap))
    return chunks

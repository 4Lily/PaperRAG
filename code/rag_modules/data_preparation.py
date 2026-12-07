import logging
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import unstructured
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_core.documents import Document
import uuid
import json
DARA_PATH="../data"
class DataPreparationModule:
    """数据准备模块 - 负责数据加载、清洗和预处理"""

    def __init__(self, data_path: str):
        self.data_path = data_path
        self.documents: List[Document] = []          # 章节级父文档
        self.chunks: List[Document] = []             # 二次切分后的子文档
        self.parent_child_map: Dict[str, str] = {}   # 子块ID -> 父文档ID
        self.parent_docs_map: Dict[str, Document] = {}  # 父文档ID -> 父文档对象

    def dataprocess(self) -> List[Document]:
        data_path = Path(self.data_path)
        records = json.loads((data_path / "manifest.json").read_text(encoding="utf-8"))

        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "H1"),
                ("##", "H2"),
                ("###", "H3"),
                ("####", "H4"),
            ],
            strip_headers=True,
            return_each_line=False,
        )
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        documents: List[Document] = []
        chunks: List[Document] = []
        self.parent_child_map = {}
        self.parent_docs_map = {}

        for record in records:
            if record["status"] != "ok":
                continue
            md_path = data_path / "markdown" / f"{record['arxiv_id']}.md"
            markdown = md_path.read_text(encoding="utf-8")
            body = markdown
            if markdown.startswith("---\n"):
                _, separator, body = markdown.partition("\n---\n")
                if not separator:
                    raise ValueError(f"找不到 YAML 头的结束线：{md_path}")
            body = body.strip()
            abstract = (record.get("abstract") or "").strip()
            if abstract:
                first_line, sep, rest = body.partition("\n")
                if first_line.startswith("# "):
                    body = f"{first_line}\n\n## Abstract\n\n{abstract}\n\n{rest.lstrip()}"
                else:
                    body = f"## Abstract\n\n{abstract}\n\n{body}"
            # 第一步：按 Markdown 标题（H1~H4）切分，得到章节级父文档
            section_docs = header_splitter.split_text(body)
            base_metadata = {k: v for k, v in record.items() if k != "abstract"}
            for sec_idx, section_doc in enumerate(section_docs):
                parent_id = f"{record['arxiv_id']}_sec_{sec_idx}"
                section_doc.metadata = {
                    **base_metadata,
                    **section_doc.metadata,
                    "parent_id": parent_id,
                    "doc_type": "parent",
                    "section_index": sec_idx,
                }
                documents.append(section_doc)
                self.parent_docs_map[parent_id] = section_doc

                # 第二步：对单个章节正文做二次切分，得到适合向量检索的子文档
                sub_docs = text_splitter.split_documents([section_doc])
                for i, chunk in enumerate(sub_docs):
                    child_id = str(uuid.uuid4())
                    chunk.metadata = {
                        **section_doc.metadata,
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "doc_type": "child",
                        "chunk_index": i,
                    }
                    self.parent_child_map[child_id] = parent_id
                    chunks.append(chunk)

                # 给父文档补回完整标题路径，方便后续直接喂给 LLM 阅读
                header_lines = [
                    f"{'#' * level} {section_doc.metadata[key]}"
                    for level, key in enumerate(("H1", "H2", "H3", "H4"), start=1)
                    if section_doc.metadata.get(key)
                ]
                if header_lines:
                    section_doc.page_content = (
                        "\n".join(header_lines) + "\n\n" + section_doc.page_content
                    )

        self.documents = documents
        self.chunks = chunks
        return self.chunks

    def get_parent_documents(
        self, child_chunks: List[Document], top_k: Optional[int] = None
    ) -> List[Document]:
        """根据检索到的子块回溯去重后的完整章节父文档（按命中子块数优先排序）"""
        parent_hit_counts: Dict[str, int] = {}

        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id")
            if not parent_id:
                chunk_id = chunk.metadata.get("chunk_id")
                parent_id = self.parent_child_map.get(chunk_id) if chunk_id else None

            if parent_id and parent_id in self.parent_docs_map:
                parent_hit_counts[parent_id] = parent_hit_counts.get(parent_id, 0) + 1

        # 命中子块越多的章节排越前；命中数相同时保持首次出现的检索顺序
        sorted_parent_ids = sorted(
            parent_hit_counts.keys(),
            key=lambda pid: parent_hit_counts[pid],
            reverse=True,
        )
        if top_k is not None:
            sorted_parent_ids = sorted_parent_ids[:top_k]

        return [self.parent_docs_map[pid] for pid in sorted_parent_ids]


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"
    if not (data_dir / "manifest.json").exists():
        fetch_script = project_root / "scripts" / "fetch_papers.py"
        subprocess.run([sys.executable, str(fetch_script)], check=True)

    dpm = DataPreparationModule(str(data_dir))
    chunks = dpm.dataprocess()

    # # 1. 总体统计
    # p_lens = [len(d.page_content) for d in dpm.documents]
    # c_lens = [len(c.page_content) for c in chunks]
    # print(f"章节父文档: {len(dpm.documents)} | min={min(p_lens)}, avg={sum(p_lens)//len(p_lens)}, max={max(p_lens)}")
    # print(f"检索子文档: {len(chunks)} | min={min(c_lens)}, avg={sum(c_lens)//len(c_lens)}, max={max(c_lens)}")

    # # 2. 抽查一个子块（看元数据和切分效果）
    # sample = chunks[5]
    # print("\n=== 示例子块 ===")
    # print("论文:", sample.metadata["short_name"], "| 章节:", sample.metadata.get("H2"), "->", sample.metadata.get("H3"))
    # print("IDs:", sample.metadata["parent_id"], sample.metadata["chunk_id"], "index=", sample.metadata["chunk_index"])
    # print("内容预览:", sample.page_content[:300])

    # # 3. 检查最短的 5 个子块（排查过短噪音块）
    # print("\n=== 最短的 5 个子块 ===")
    # for c in sorted(chunks, key=lambda x: len(x.page_content))[:5]:
    #     print(f"[{len(c.page_content)} chars] {c.metadata['short_name']} | {c.metadata.get('H2')} -> {c.page_content!r}")

    # # 4. 模拟检索 + 父章节回溯
    # keyword = "serialized"
    # hit_chunks = [c for c in chunks if keyword.lower() in c.page_content.lower()]
    # parents = dpm.get_parent_documents(hit_chunks, top_k=3)
    # print(f"\n=== 关键词 '{keyword}' 命中 {len(hit_chunks)} 个子块 -> 回溯 Top-3 父章节 ===")
    # for p in parents:
    #     print(f"- {p.metadata['short_name']} | {p.metadata['parent_id']} | {p.metadata.get('H2')} / {p.metadata.get('H3')} ({len(p.page_content)} chars)")


"""Fetch ArXiv HTML5 (with ar5iv fallback) and parse LaTeXML HTML into Markdown."""

from __future__ import annotations

# --- 标准库：路径、序列化、正则与结构化数据 ---
import json  # 读写 data/manifest.json 与解析统计/元数据
import re  # 规整空白、清洗引用格式与统一公式/标题 Markdown 语法
import time  # 控制 ArXiv/ar5iv 请求间隔，避免触发限流
import xml.etree.ElementTree as ET  # 解析 ArXiv Atom API 返回的官方元数据 XML
from dataclasses import asdict, dataclass, field  # 定义结构化对象并转为可序列化的字典
from pathlib import Path  # 管理 data/raw_html、data/papers_md 等本地路径
from typing import Any

# --- 第三方库：抓取与 LaTeXML DOM 解析 ---
import ftfy  # 修复文本中的异常 Unicode、连字（如 fi/fl）及编码伪影
import requests  # 下载 ArXiv HTML5 / ar5iv 原始页面
from bs4 import BeautifulSoup  # 解析 HTML DOM（运行时搭配已安装的 lxml 解析器）

# --- 目录与输出路径 ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_HTML_DIR = PROJECT_ROOT / "data" / "raw_html"  # 缓存下载的原始 HTML，供离线重复解析
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifest.json"  # 记录每篇论文的抓取状态与结构统计
MARKDOWN_PATH= PROJECT_ROOT/"data"/"markdown"
# 核心语料清单：5 篇视觉 / 3D 点云代表性论文
PAPERS: list[dict[str, str]] = [
    {
        "arxiv_id": "2312.10035",
        "short_name": "PTv3",
        "venue": "CVPR 2024 Oral",
        "topic": "3D Point Cloud Backbone",
    },
    {
        "arxiv_id": "2503.16429",
        "short_name": "Sonata",
        "venue": "CVPR 2025",
        "topic": "3D Point Cloud Self-Supervised Learning",
    },
    {
        "arxiv_id": "2503.11651",
        "short_name": "VGGT",
        "venue": "CVPR 2025 Best Paper",
        "topic": "Feed-Forward 3D Geometry Foundation Model",
    },
    {
        "arxiv_id": "2403.17888",
        "short_name": "2DGS",
        "venue": "SIGGRAPH 2024",
        "topic": "3D Surface Reconstruction & Radiance Fields",
    },
    {
        "arxiv_id": "2508.10104",
        "short_name": "DINOv3",
        "venue": "Meta AI 2025",
        "topic": "2D Vision Self-Supervised Foundation Model",
    },
]

# 标明学术研究用途的请求头，降低被 ArXiv 拦截的概率
HEADERS = {
    "User-Agent": "PaperRAG-CorpusFetcher/1.0 (Academic research; local RAG study)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def inspect_ltx_html(html_text: str) -> dict[str, Any]:
    """校验页面是否为有效的 LaTeXML HTML，并统计标题、章节、表格、公式和图片数量。"""
    soup = BeautifulSoup(html_text, "lxml")

    # 优先取 LaTeXML 文档主标题，缺失时退回 HTML <title>
    title_el = soup.select_one("h1.ltx_title_document") or soup.find("title")
    title = " ".join(title_el.get_text(" ", strip=True).split()) if title_el else ""

    # 统计核心学术结构节点，用于质量核验和 manifest 记录
    sections = soup.select("section.ltx_section, section.ltx_subsection, section.ltx_subsubsection")
    tables = soup.select("figure.ltx_table, table.ltx_tabular")
    table_figures = soup.select("figure.ltx_table")
    equations = soup.select("table.ltx_equation, table.ltx_equationgroup")
    math_tags = soup.find_all("math")
    figures = soup.select("figure.ltx_figure")

    # 判断是否存在 LaTeXML 主体容器，过滤 200 但实际为报错/未渲染的页面
    has_ltx = bool(soup.select_one("article.ltx_document, div.ltx_page_main, section.ltx_section"))
    return {
        "has_ltx_structure": has_ltx,
        "title": title,
        "section_count": len(sections),
        "table_figure_count": len(table_figures),
        "tabular_or_table_count": len(tables),
        "block_equation_count": len(equations),
        "math_tag_count": len(math_tags),
        "figure_count": len(figures),
    }


def fetch_one(session: requests.Session, paper: dict[str, str]) -> dict[str, Any]:
    """抓取单篇论文的 HTML：优先 ArXiv 官方 HTML5，失败或结构不完整时回退到 ar5iv。"""
    arxiv_id = paper["arxiv_id"]
    candidate_urls = [
        f"https://arxiv.org/html/{arxiv_id}",
        f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}",
    ]

    last_error = ""
    for url in candidate_urls:
        try:
            resp = session.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
            if resp.status_code != 200:
                last_error = f"{url} -> HTTP {resp.status_code}"
                continue

            # 统一解码为 UTF-8，并校验 LaTeXML 章节结构是否完整
            resp.encoding = resp.encoding or "utf-8"
            html_text = resp.text
            stats = inspect_ltx_html(html_text)
            if not stats["has_ltx_structure"] or stats["section_count"] == 0:
                last_error = f"{url} -> Missing LaTeXML section structure"
                continue

            # 校验通过后落盘原始 HTML，并返回包含统计信息的元数据记录
            out_path = RAW_HTML_DIR / f"{arxiv_id}.html"
            out_path.write_text(html_text, encoding="utf-8")
            return {
                **paper,
                "status": "ok",
                "source_url": resp.url,
                "html_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": out_path.stat().st_size,
                **stats,
            }
        except Exception as exc:  # noqa: BLE001
            last_error = f"{url} -> {type(exc).__name__}: {exc}"

    # 所有候选源都失败时记录最后一次错误原因，不中断整批任务
    return {
        **paper,
        "status": "failed",
        "error": last_error,
    }

@dataclass
class PaperMetadata:
    """清洗并补全后的论文级元数据，用于写入 Markdown Frontmatter 和下游切块上下文。"""

    arxiv_id: str
    short_name: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str = ""
    topic: str = ""
    published: str = ""
    categories: list[str] = field(default_factory=list)
    abstract: str = ""
    source_url: str = ""
    html_path: str = ""


def clean_text(text: str) -> str:
    """修复异常 Unicode/连字，并将换行与特殊空白折叠为单个普通空格。"""
    if not text:
        return ""
    fixed = ftfy.fix_text(text)
    return re.sub(r"\s+", " ", fixed).strip()


def fetch_arxiv_api_metadata(
    arxiv_ids: list[str],
    session: requests.Session | None = None,
    timeout: int = 30,
) -> dict[str, dict[str, Any]]:
    """一次请求 ArXiv Atom API，批量获取干净的官方标题、作者、摘要、发表日期与分类。"""
    if not arxiv_ids:
        return {}

    api_url = "https://export.arxiv.org/api/query"
    params = {
        "id_list": ",".join(arxiv_ids),
        "max_results": len(arxiv_ids),
    }

    try:
        client = session or requests
        resp = client.get(api_url, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except (requests.RequestException, ET.ParseError) as exc:
        print(f"[WARN] ArXiv API metadata fetch failed, falling back to HTML: {exc}", flush=True)
        return {}

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    meta_by_id: dict[str, dict[str, Any]] = {}

    for entry in root.findall("atom:entry", ns):
        id_text = entry.findtext("atom:id", default="", namespaces=ns).strip()
        if not id_text:
            continue
        # 将形如 http://arxiv.org/abs/2312.10035v2 的链接归一化为 2312.10035
        raw_id = id_text.rsplit("/", maxsplit=1)[-1]
        norm_id = re.sub(r"v\d+$", "", raw_id)

        title = clean_text(entry.findtext("atom:title", default="", namespaces=ns))
        abstract = clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
        published_raw = entry.findtext("atom:published", default="", namespaces=ns).strip()
        published = published_raw[:10] if len(published_raw) >= 10 else published_raw

        authors = [
            clean_text(name_el.text or "")
            for name_el in entry.findall("atom:author/atom:name", ns)
            if name_el.text and clean_text(name_el.text)
        ]
        categories = [
            cat_el.attrib["term"].strip()
            for cat_el in entry.findall("atom:category", ns)
            if cat_el.attrib.get("term")
        ]

        meta_by_id[norm_id] = {
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "published": published,
            "categories": categories,
        }

    return meta_by_id


def extract_html_metadata(soup: BeautifulSoup) -> dict[str, Any]:
    """从本地 LaTeXML HTML 中离线抽取并清洗标题、摘要与作者列表（可作 API 兜底）。"""
    # 1. 标题：用 get_text("") 拼接避免 \textsc 等小标签被强行插空格（如 PTv3）
    title_el = soup.select_one("h1.ltx_title_document") or soup.find("title")
    title = clean_text(title_el.get_text("", strip=False)) if title_el else ""

    # 2. 摘要：优先取 div.ltx_abstract；缺失时回退查找第一节之前的 Abstract 段落（兼容 VGGT）
    abstract = ""
    abstract_el = soup.select_one("div.ltx_abstract")
    if abstract_el:
        paragraphs = [
            clean_text(p.get_text(" ", strip=True))
            for p in abstract_el.select("p.ltx_p")
        ]
        paragraphs = [p for p in paragraphs if p]
        if paragraphs:
            abstract = " ".join(paragraphs)
        else:
            raw_abs = clean_text(abstract_el.get_text(" ", strip=True))
            abstract = re.sub(r"^Abstract[:.\s]*", "", raw_abs, flags=re.IGNORECASE)
    else:
        first_sec = soup.select_one("section.ltx_section")
        if first_sec:
            for sib in first_sec.find_previous_siblings("div", class_="ltx_para"):
                if clean_text(sib.get_text(" ", strip=True)).rstrip(":.").lower() == "abstract":
                    next_para = sib.find_next_sibling("div", class_="ltx_para")
                    if next_para:
                        abstract = clean_text(next_para.get_text(" ", strip=True))
                    break

    # 3. 作者：按常见 Unicode 宽空格/逗号切分，过滤邮箱与机构行并去重
    authors: list[str] = []
    seen: set[str] = set()
    for node in soup.select("span.ltx_personname"):
        raw = ftfy.fix_text(node.get_text("", strip=False))
        if "@" in raw or "corresponding author" in raw.lower():
            continue
        for part in re.split(r"[\u2002\u2003\u2005,\n;]+", raw):
            # 去除作者名末尾的脚注星号/上标数字（如 *, †, 1）
            cleaned = re.sub(r"[\*\†\‡\§\d]+$", "", clean_text(part)).strip()
            if not cleaned or len(cleaned) < 2:
                continue
            if cleaned not in seen:
                seen.add(cleaned)
                authors.append(cleaned)

    return {
        "title": title,
        "abstract": abstract,
        "authors": authors,
    }


def build_paper_metadata(
    record: dict[str, Any],
    soup: BeautifulSoup,
    api_meta: dict[str, Any] | None = None,
) -> PaperMetadata:
    """融合 manifest 手工配置、ArXiv 官方 API 与本地 HTML 抽取结果，生成统一论文元数据。"""
    api = api_meta or {}
    html_meta = extract_html_metadata(soup)

    arxiv_id = str(record.get("arxiv_id", "")).strip()
    venue = clean_text(str(record.get("venue", "")))
    published = clean_text(str(api.get("published", "")))

    # 优先顺序：官方 API > 本地 HTML 抽取 > manifest 原记录
    title = clean_text(
        api.get("title")
        or html_meta.get("title")
        or str(record.get("title", ""))
    )
    abstract = clean_text(api.get("abstract") or html_meta.get("abstract") or "")
    authors = [clean_text(a) for a in (api.get("authors") or html_meta.get("authors") or []) if clean_text(a)]
    categories = [clean_text(c) for c in (api.get("categories") or []) if clean_text(c)]

    # 推断年份：优先 published 日期，其次 venue 中的四位年份，最后回退 arxiv_id 前两位
    year: int | None = None
    if len(published) >= 4 and published[:4].isdigit():
        year = int(published[:4])
    else:
        venue_year = re.search(r"\b(20\d{2})\b", venue)
        if venue_year:
            year = int(venue_year.group(1))
        elif len(arxiv_id) >= 2 and arxiv_id[:2].isdigit():
            year = 2000 + int(arxiv_id[:2])

    return PaperMetadata(
        arxiv_id=arxiv_id,
        short_name=clean_text(str(record.get("short_name", ""))),
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        topic=clean_text(str(record.get("topic", ""))),
        published=published,
        categories=categories,
        abstract=abstract,
        source_url=str(record.get("source_url", "")).strip(),
        html_path=str(record.get("html_path", "")).strip(),
    )


def render_frontmatter(meta: PaperMetadata) -> str:
    """将 PaperMetadata 渲染为标准 YAML Frontmatter，写入输出 Markdown 顶部。"""
    def yaml_str(value: str) -> str:
        # JSON 字符串在 YAML 1.2 中完全合法，可安全转义冒号、引号和反斜杠
        return json.dumps(value, ensure_ascii=False)

    lines = [
        "---",
        f"arxiv_id: {yaml_str(meta.arxiv_id)}",
        f"short_name: {yaml_str(meta.short_name)}",
        f"title: {yaml_str(meta.title)}",
        f"year: {meta.year if meta.year is not None else 'null'}",
        f"venue: {yaml_str(meta.venue)}",
        f"topic: {yaml_str(meta.topic)}",
        f"published: {yaml_str(meta.published)}",
        f"source_url: {yaml_str(meta.source_url)}",
        f"html_path: {yaml_str(meta.html_path)}",
    ]

    if meta.categories:
        lines.append("categories:")
        lines.extend(f"  - {yaml_str(cat)}" for cat in meta.categories)
    else:
        lines.append("categories: []")

    if meta.authors:
        lines.append("authors:")
        lines.extend(f"  - {yaml_str(author)}" for author in meta.authors)
    else:
        lines.append("authors: []")

    lines.append(f"abstract: {yaml_str(meta.abstract)}")
    lines.append("---")
    return "\n".join(lines) + "\n"

def render_markdown_body(soup: BeautifulSoup) -> str:
    article = soup.select_one("article.ltx_document")
    if article is None:
        return ""

    heading_prefix = {"h1": "#", "h2": "##", "h3": "###", "h4": "####"}
    blocks: list[str] = []

    nodes = article.select(
        "h1.ltx_title_document, h2.ltx_title_section, "
        "h3.ltx_title_subsection, h4.ltx_title_subsubsection, "
        "section p.ltx_p"
    )
    for node in nodes:
        text = clean_text(node.get_text())
        if not text:
            continue

        prefix = heading_prefix.get(node.name)
        blocks.append(f"{prefix} {text}" if prefix else text)

    return "\n\n".join(blocks)
    
def main() -> None:
    """批量抓取论文 HTML、补全元数据，并汇总写入 data/manifest.json。"""
    RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)
    MARKDOWN_PATH.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # 复用 TCP 连接，按顺序抓取并在请求之间留出间隔防限流
    with requests.Session() as session:
        for idx, paper in enumerate(PAPERS):
            print(f"[{idx + 1}/{len(PAPERS)}] Fetching {paper['short_name']} ({paper['arxiv_id']})...", flush=True)
            record = fetch_one(session, paper)
            results.append(record)
            if record["status"] == "ok":
                print(
                    f"  OK: {record['source_url']} | "
                    f"{record['size_bytes'] / 1024:.1f} KB | "
                    f"sections={record['section_count']}, "
                    f"tables={record['table_figure_count']}, "
                    f"eqs={record['block_equation_count']}, "
                    f"math={record['math_tag_count']}",
                    flush=True,
                )
            else:
                print(f"  FAILED: {record['error']}", flush=True)

            if idx < len(PAPERS) - 1:
                time.sleep(1.5)

        arxiv_ids = [record["arxiv_id"] for record in results if record["status"] == "ok"]
        api_metadata = fetch_arxiv_api_metadata(arxiv_ids, session=session)

    for record in results:
        if record["status"] != "ok":
            continue
        html_path = PROJECT_ROOT / record["html_path"]
        soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "lxml")
        paper_metadata = build_paper_metadata(record, soup, api_metadata.get(record["arxiv_id"]))
        record.update(asdict(paper_metadata))
        md_path = MARKDOWN_PATH / f"{paper_metadata.arxiv_id}.md"
        md=render_frontmatter(paper_metadata)+"\n"+render_markdown_body(soup)
        md_path.write_text(md,encoding="utf-8")
    # 写出语料清单，供后续解析与切块阶段读取论文元信息和本地路径
    MANIFEST_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_count = sum(1 for r in results if r["status"] == "ok")
    print(f"\nDone: {ok_count}/{len(PAPERS)} papers saved to {RAW_HTML_DIR}")
    print(f"Manifest written to {MANIFEST_PATH}")
    
if __name__ == "__main__":
    main()

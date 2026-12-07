# PaperRAG

面向计算机视觉与 3D 视觉学术论文的模块化 RAG（检索增强生成）问答系统。  
项目通过抓取 ArXiv HTML5 / ar5iv（LaTeXML）论文源码并解析为结构化 Markdown，结合**章节级父文档 + 细粒度子块**的两阶段切分策略、多语言向量检索与大模型生成，实现跨论文技术细节检索与问答。

---

## 核心特性与架构

```text
ArXiv HTML5 / ar5iv
        │
        ▼  scripts/fetch_papers.py
结构化 Markdown + YAML Frontmatter + manifest.json
        │
        ▼  code/rag_modules/data_preparation.py
两阶段父子切分：
  ├── 父文档：MarkdownHeaderTextSplitter (H1~H4 完整章节 + Abstract)
  └── 子文档：RecursiveCharacterTextSplitter (chunk_size=1200, overlap=200)
        │
        ▼  code/rag_modules/index_construction.py   [开发中]
本地嵌入模型（BAAI/bge-m3 等） + 向量索引构建与持久化
        │
        ▼  code/rag_modules/retrieval_optimization.py [规划中]
子块检索 / 混合检索 + 父章节回溯去重 (get_parent_documents)
        │
        ▼  code/rag_modules/generation_integration.py [规划中]
上下文拼装与 LLM 问答生成（附论文与章节溯源）
```

### 当前进度
- [x] **论文语料抓取与解析**（[scripts/fetch_papers.py](scripts/fetch_papers.py)）：抓取 ArXiv HTML5 / ar5iv 与 ArXiv Atom API 元数据，清洗输出 Markdown 与 `data/manifest.json`
- [x] **数据准备与父子切分**（[code/rag_modules/data_preparation.py](code/rag_modules/data_preparation.py)）：注入 `## Abstract`、按 `H1~H4` 生成章节级父文档、二次切分检索子块，并提供 `get_parent_documents()` 按命中子块数回溯完整章节
- [ ] **向量索引构建**（[code/rag_modules/index_construction.py](code/rag_modules/index_construction.py)）：接入本地 `BAAI/bge-m3` 构建并持久化向量索引
- [ ] **检索优化**（[code/rag_modules/retrieval_optimization.py](code/rag_modules/retrieval_optimization.py)）：向量检索、BM25 混合检索与元数据过滤
- [ ] **问答生成与主入口**（[code/rag_modules/generation_integration.py](code/rag_modules/generation_integration.py)、[code/main.py](code/main.py)）
- [ ] **V1.5 / V2 扩展**：补全 HTML 表格与图注解析；利用多模态模型（Visualized-BGE / SigLIP）支持论文配图检索

---

## 内置论文语料

当前语料库收录 5 篇代表性 2D / 3D 视觉论文（解析后共 127 个章节父文档、386 个检索子块）：

| 简称 | ArXiv ID | 会议 / 来源 | 主题 |
| --- | --- | --- | --- |
| **PTv3** | `2312.10035` | CVPR 2024 Oral | 3D Point Cloud Backbone |
| **2DGS** | `2403.17888` | SIGGRAPH 2024 | 3D Surface Reconstruction & Radiance Fields |
| **VGGT** | `2503.11651` | CVPR 2025 Best Paper | Feed-Forward 3D Geometry Foundation Model |
| **Sonata** | `2503.16429` | CVPR 2025 | 3D Point Cloud Self-Supervised Learning |
| **DINOv3** | `2508.10104` | Meta AI 2025 | 2D Vision Self-Supervised Foundation Model |

---

## 项目结构

```text
PaperRAG/
├── code/
│   ├── rag_modules/
│   │   ├── data_preparation.py        # 数据加载、Abstract 注入、两阶段父子切分与回溯
│   │   ├── index_construction.py      # 嵌入模型加载与向量索引构建
│   │   ├── retrieval_optimization.py  # 检索优化模块
│   │   └── generation_integration.py  # LLM 生成集成模块
│   ├── config.py                      # 全局配置
│   ├── main.py                        # 系统主入口
│   └── requirements.txt               # Python 依赖清单
├── data/
│   ├── manifest.json                  # 论文元信息与解析统计清单
│   └── markdown/                      # 清洗后的论文 Markdown 文件
├── scripts/
│   ├── fetch_papers.py                # 抓取 ArXiv HTML5 / API 元数据并转 Markdown
│   ├── download_models.py             # 下载 / 校验本地模型权重缓存
│   ├── check_environment.py           # 本地依赖、模型与设备自检
│   └── start-databases.ps1            # 启动 WSL Docker 中的 Milvus 与 Neo4j
├── activate.ps1                       # 激活项目内置环境与缓存路径（PowerShell）
├── compose.yaml                       # Milvus & Neo4j Docker Compose 配置
├── milvus-etcd.yaml                   # Milvus 内嵌 etcd 配置
└── .env.example                       # 环境变量模板（复制为 .env 后填写密钥）
```

> 注：`.conda/`、`models/`、`.env`、`data/raw_html/`、`code/vector_index/` 等大文件与敏感配置已在 `.gitignore` 中忽略。

---

## 快速开始

### 1. 激活环境并自检（Windows PowerShell）

项目使用目录内独立的 Python 3.12.7 环境（`.conda`）与本地模型缓存（`models/`）。在项目根目录执行：

```powershell
. .\activate.ps1
$env:HF_HUB_OFFLINE = '1'
python .\scripts\check_environment.py
```

- 使用 GPU 验证时附加 `--device cuda`；
- 在 VS Code 中将 Python 解释器选为项目内的 `.conda\python.exe`；
- 重装依赖前若受代理影响，可在当前会话执行 `$env:NO_PROXY = '*'` 后再安装 `code/requirements.txt`。

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，按需填写 LLM API Key 与数据库配置：

```powershell
Copy-Item .env.example .env
```

### 3. 拉取 / 更新论文语料与测试切分

```powershell
# 抓取并解析 5 篇论文到 data/markdown/ 与 data/manifest.json
python .\scripts\fetch_papers.py

# 运行数据准备模块（章节级父文档 + 二次子块切分）
python .\code\rag_modules\data_preparation.py
```

---

## 本地模型权重与缓存

Hugging Face 权重缓存位于 `models/huggingface/hub`，NLTK 数据位于 `models/nltk_data`。环境迁移后如需补齐模型权重，可在能访问 Hugging Face 的 PowerShell 会话中运行：

```powershell
python .\scripts\download_models.py
```

| 用途 | 模型 / 工具 |
| --- | --- |
| 多语言论文检索（推荐） | `BAAI/bge-m3` |
| 英文 / 中文文本嵌入 | `BAAI/bge-base-en-v1.5`、`BAAI/bge-small-en`、`BAAI/bge-small-zh-v1.5`、`BAAI/bge-large-zh-v1.5` |
| 词级重排 | `bert-base-uncased` |
| 多模态检索（V2 规划） | `google/siglip-base-patch16-256-multilingual`、`models/bge/Visualized_base_en_v1.5.pth` |
| PDF 解析与 OCR | `unstructuredio/yolo_x_layout`、Tesseract（中/英）、Poppler、NLTK |

> 代码中可通过 `cache_folder=".../models/huggingface/hub"` 与 `local_files_only=True` 实现完全离线加载。

---

## 数据库服务（可选：Milvus / Neo4j）

FAISS 与 Chroma 可直接在 Python 进程内离线运行；如需使用 Milvus 或 Neo4j（通过独立 WSL 2 发行版 `PaperRAG-Docker` 运行）：

```powershell
# 启动 Milvus 与 Neo4j 并等待健康检查通过
.\scripts\start-databases.ps1

# 查看容器状态
wsl.exe -d PaperRAG-Docker -- docker compose --profile milvus --profile neo4j ps
```

| 服务 | 连接地址 | 说明 |
| --- | --- | --- |
| **Milvus** | `http://127.0.0.1:19530` | 单机模式（内嵌 etcd，数据存于 Docker 卷） |
| **Neo4j** | `bolt://127.0.0.1:7687` / `http://127.0.0.1:7474` | 用户名 `neo4j`，密码取自 `.env` 中 `NEO4J_PASSWORD` |

---

## 参考致谢

开发环境与基础架构参考 [Datawhale All in RAG](https://github.com/datawhalechina/all-in-rag)（第 1–9 章，基线提交 `df20779`），并针对学术论文场景做了 HTML5 解析、章节级父子切分与多语言检索适配。

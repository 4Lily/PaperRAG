# PaperRAG 开发环境

环境以 Datawhale All in RAG 主线第 1–9 章为基准，对应本机教程提交 `df20779`。PaperRAG 使用项目目录内的 Python 3.12.7、OCR 工具和模型缓存。

## 日常使用

在 PaperRAG 根目录打开 PowerShell。

```powershell
. .\activate.ps1
$env:HF_HUB_OFFLINE = '1'
python .\scripts\check_environment.py
```

用 GPU 验证时，在最后一条命令加 `--device cuda`。VS Code 的 Python 解释器选项目里的 `.conda\python.exe`。在 PowerShell 中激活环境会同时设置 Hugging Face 缓存和 OCR 的路径。Python 代码可以设置 `local_files_only=True`，通过 `BAAI/bge-small-zh-v1.5` 这一模型 ID 读取缓存。

`code/requirements.txt` 记录项目的依赖。重新安装前可以在当前 PowerShell 会话设置 `$env:NO_PROXY = '*'`，让 pip 直连。

## 权重和工具

| 用途 | 资源 |
| --- | --- |
| C8 中文文本嵌入 | `BAAI/bge-small-zh-v1.5` |
| 英文检索、进阶嵌入 | `BAAI/bge-small-en`、`BAAI/bge-base-en-v1.5`、`BAAI/bge-large-zh-v1.5`、`BAAI/bge-m3` |
| 教程中的词级重排 | `bert-base-uncased` |
| 多模态检索 | `google/siglip-base-patch16-256-multilingual`、`models/bge/Visualized_base_en_v1.5.pth` |
| PDF 解析与 OCR | `unstructuredio/yolo_x_layout`、Tesseract（简体中文和英语）、Poppler、NLTK 数据 |

Hugging Face 缓存在 `models/huggingface/hub`，NLTK 数据位于 `models/nltk_data`。Visualized BGE 的 C3 示例从教程仓库下的 `code/C3/visual_bge` 导入实现。在 PaperRAG 中复用时，将权重参数改为本项目中的 `.pth` 路径。

如果迁移项目后需要补齐权重，在可直连 Hugging Face 的 PowerShell 会话中运行 "python .\scripts\download_models.py"。脚本优先复用已有缓存。

## 生成 API 和图数据库

C8、C9 的生成环节使用 Moonshot API。在项目根目录的 `.env` 中填写所用服务的密钥，变量名见 `.env.example`。入口程序从项目根目录加载 `.env`。本地向量检索和 OCR 可以离线运行。

FAISS 与 Chroma 可在 Python 进程内运行。Milvus 和 Neo4j 运行在独立的 WSL 2 发行版 `PaperRAG-Docker` 中。Milvus 使用内嵌 etcd 和本地存储，两个数据库的数据都保存在 Docker 命名卷中。WSL 磁盘位于项目的 `.docker-wsl` 目录。

Windows 重启或退出 WSL 后，在 PaperRAG 根目录执行下列命令。启动脚本会等待两项服务健康。

```powershell
.\scripts\start-databases.ps1
```

从 PaperRAG 根目录查看服务状态。

```powershell
wsl.exe -d PaperRAG-Docker -- docker compose --profile milvus --profile neo4j ps
```

Milvus 连接地址为 `http://127.0.0.1:19530`。Neo4j 的 Bolt 地址为 `bolt://127.0.0.1:7687`，浏览器界面为 `http://127.0.0.1:7474`，用户名为 `neo4j`，密码取自项目的 `.env`。C9 教程的菜谱图数据可按教程导入。

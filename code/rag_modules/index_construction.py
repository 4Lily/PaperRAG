from pathlib import Path
import sys
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import torch

project_root = Path(__file__).resolve().parents[2]
cache_dir = str(project_root / "models" / "huggingface" / "hub")
device = "cuda" if torch.cuda.is_available() else "cpu"

class IndexConstructionModule:
    """索引构建模块 - 负责向量化和索引构建"""

    def __init__(self, model_name: str = "BAAI/bge-m3",
                    index_save_path: str = "./vector_index"):
        self.model_name = model_name
        self.index_save_path = index_save_path
        self.embeddings = None
        self.vectorstore = None
        self.setup_embeddings()

    def setup_embeddings(self):
        """初始化嵌入模型"""
        device="cuda" if torch.cuda.is_available else "cpu"
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            cache_folder=cache_dir,
            model_kwargs={'device': device,
                          "local_files_only": True, 
             } # 强制走本地缓存，不联网检查},
            encode_kwargs={'normalize_embeddings': True}
        )

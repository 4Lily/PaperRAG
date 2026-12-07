"""Check the offline text retrieval dependencies in the PaperRAG environment."""

import argparse
import os
from pathlib import Path

models_dir = Path(__file__).resolve().parents[1] / "models"
os.environ.setdefault("HF_HOME", str(models_dir / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(models_dir / "huggingface" / "hub"))
os.environ["HF_HUB_OFFLINE"] = "1"

import jieba
import torch
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device = parser.parse_args().device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")

    embedding = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={"device": device, "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    documents = [
        Document(page_content="向量嵌入模型用于文本语义检索。"),
        Document(page_content="西红柿炒鸡蛋是一道家常菜。"),
        Document(page_content="明天可能会下雨。"),
    ]
    query = "文本语义检索"
    index = FAISS.from_documents(documents, embedding)
    dense_result = index.similarity_search(query, k=1)[0]
    bm25 = BM25Retriever.from_documents(documents, preprocess_func=jieba.lcut, k=1)
    sparse_result = bm25.invoke(query)[0]
    if any(result.page_content != documents[0].page_content for result in (dense_result, sparse_result)):
        raise RuntimeError("The offline retrieval check returned an unexpected result.")

    print(f"OK: BGE ({index.index.d} dimensions), FAISS and jieba/BM25 on {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name()} (CUDA {torch.version.cuda})")


if __name__ == "__main__":
    main()

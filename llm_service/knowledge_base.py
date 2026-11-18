from __future__ import annotations
import logging
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import TYPE_CHECKING

from langchain_community.vectorstores import Chroma

if TYPE_CHECKING:
    from langchain_core.documents import Document

from llm_service.embedding import get_embedding_model
from llm_service.config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION

logger = logging.getLogger(__name__)


def load_documents(data_dir: str) -> list[Document]:
    """加载 data/raw/ 下所有 .md 文件。"""
    loader = DirectoryLoader(
        data_dir,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()
    logger.info("Loaded %d documents from %s", len(docs), data_dir)
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """按段落切分文档，chunk 大小 300 字符，重叠 50 字符。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info("Split into %d chunks", len(chunks))
    return chunks


def build_knowledge_base(data_dir: str, persist_dir: str) -> Chroma:
    """完整构建知识库：加载 → 切分 → 向量化 → 存入 Chroma。"""
    docs = load_documents(data_dir)
    chunks = split_documents(docs)
    embedding = get_embedding_model()

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        logger.info("Removing existing Chroma data at %s", persist_dir)
        import shutil
        shutil.rmtree(persist_dir)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=persist_dir,
        collection_name=CHROMA_COLLECTION,
    )
    logger.info("Knowledge base built: %d chunks indexed at %s", len(chunks), persist_dir)
    return vectorstore


def get_knowledge_base(persist_dir: str) -> Chroma:
    """加载已持久化的知识库。"""
    embedding = get_embedding_model()
    return Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding,
        collection_name=CHROMA_COLLECTION,
    )


def main() -> int:
    """CLI entry point to build or rebuild the local Chroma vector store."""
    from pathlib import Path

    raw_dir = Path(__file__).resolve().parent / "data" / "raw"
    build_knowledge_base(str(raw_dir), CHROMA_PERSIST_DIR)
    print(f"Chroma knowledge base built at: {CHROMA_PERSIST_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

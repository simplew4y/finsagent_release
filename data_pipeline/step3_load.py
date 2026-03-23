"""
Step 3: 将 chunks 写入 Chroma 向量库
读取 *_chunks.json，embedding 调用 API，写入 chroma / ts_chroma，并建立 BM25 索引。

用法:
    python step3_load.py <chunks_dir> --collection <name> --config <config.yaml>

chunks_dir: 包含 *_chunks.json 的目录
collection:  Chroma collection 名称（例如 "zeekr"）
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import yaml
from tqdm import tqdm
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("step3_load.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

STEP2_SUFFIX = "_chunks.json"
BATCH_SIZE = 100


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_embeddings(config: dict) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        base_url=config["embeddings_base_url"],
        api_key=config["embeddings_api_key"],
        model=config["embeddings_model_name"],
    )


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_chunks_from_dir(chunks_dir: Path) -> tuple[list[str], list[dict], list[str], set[str]]:
    """
    读取目录下所有 *_chunks.json，返回:
      content_list, metadata_list, doc_id_list, title_summaries
    跨文件按 date_published 去重（保留最新）。
    """
    content_dict: dict[str, tuple[str, dict]] = {}  # hash -> (content, metadata)
    title_summaries: set[str] = set()
    gid = 0

    files = sorted(chunks_dir.glob(f"*{STEP2_SUFFIX}"))
    logger.info(f"Found {len(files)} *{STEP2_SUFFIX} file(s)")

    for json_file in files:
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not data:
            continue

        header = data[0]
        page_start = int(header.get("start", 1))
        page_end = int(header.get("end", 9999))
        date_published = header.get("date_published", "")
        filename = json_file.name
        count = 0

        for item in data[1:]:
            content = item.get("content", "").strip()
            page_number = int(item.get("page_number", 1))
            bundle_id = item.get("bundle_id")
            title_summary = item.get("title_summary", "")

            if not content:
                continue
            if not (page_start <= page_number <= page_end):
                continue

            doc_id = hash_content(content)
            metadata: dict = {
                "filename": filename,
                "page_number": page_number,
                "date_published": date_published,
                "doc_id": doc_id,
                "global_id": gid,
            }
            gid += 1
            if bundle_id:
                metadata["bundle_id"] = bundle_id
            if title_summary:
                metadata["title_summary"] = title_summary
                title_summaries.add(title_summary)

            if doc_id in content_dict:
                _, existing_meta = content_dict[doc_id]
                if date_published > existing_meta["date_published"]:
                    content_dict[doc_id] = (content, metadata)
            else:
                content_dict[doc_id] = (content, metadata)

            count += 1

        logger.info(f"  {filename}: {count} chunks")

    logger.info(f"Total unique chunks: {len(content_dict)}")

    content_list = [v[0] for v in content_dict.values()]
    metadata_list = [v[1] for v in content_dict.values()]
    doc_id_list = [m["doc_id"] for m in metadata_list]

    # 设置 prev/next chunk 链接（同文件内相邻）
    for i, meta in enumerate(metadata_list):
        if i > 0 and metadata_list[i - 1]["filename"] == meta["filename"]:
            meta["prev_chunk_id"] = doc_id_list[i - 1]
        else:
            meta["prev_chunk_id"] = ""
        if i < len(metadata_list) - 1 and metadata_list[i + 1]["filename"] == meta["filename"]:
            meta["next_chunk_id"] = doc_id_list[i + 1]
        else:
            meta["next_chunk_id"] = ""

    return content_list, metadata_list, doc_id_list, title_summaries


def build_bm25_index(chroma: Chroma, save_dir: str):
    """从 chroma 取出所有文档，建立并保存 BM25 索引。"""
    # 延迟导入，避免未安装时影响整个脚本
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from utils.bm25Retriever import load_from_chroma_and_save  # type: ignore

    result = chroma.get()
    documents = [
        Document(page_content=content, metadata=meta)
        for content, meta in zip(result["documents"], result["metadatas"])
    ]
    os.makedirs(save_dir, exist_ok=True)
    load_from_chroma_and_save(documents, save_dir)
    logger.info(f"BM25 index saved to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Step 3: Load chunks into Chroma")
    parser.add_argument("chunks_dir", help="包含 *_chunks.json 的目录")
    parser.add_argument("--collection", required=True, help="Chroma collection 名称")
    parser.add_argument("--config", default="config/production.yaml", help="配置文件路径")
    parser.add_argument("--no-bm25", action="store_true", help="跳过 BM25 索引构建")
    args = parser.parse_args()

    config = load_config(args.config)
    persist_dir = config["persist_directory"]
    collection_name = args.collection

    chunks_dir = Path(args.chunks_dir)
    if not chunks_dir.is_dir():
        print(f"ERROR: {chunks_dir} is not a directory")
        sys.exit(1)

    # --- 初始化 embedding ---
    logger.info(f"Embedding model: {config['embeddings_model_name']} via {config['embeddings_base_url']}")
    embeddings = make_embeddings(config)

    # --- 初始化 Chroma collections ---
    chroma_path = os.path.join(persist_dir, "chroma")
    ts_chroma_path = os.path.join(persist_dir, "ts_chroma")

    chroma = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=chroma_path,
        collection_metadata={"hnsw:space": "cosine"},
    )
    ts_chroma = Chroma(
        collection_name=f"ts_{collection_name}",
        embedding_function=embeddings,
        persist_directory=ts_chroma_path,
        collection_metadata={"hnsw:space": "cosine"},
    )

    # 清空旧数据
    chroma.reset_collection()
    ts_chroma.reset_collection()
    logger.info(f"Collections reset: {collection_name}, ts_{collection_name}")

    # --- 读取 chunks ---
    content_list, metadata_list, doc_id_list, title_summaries = load_chunks_from_dir(chunks_dir)

    # --- 写入 ts_chroma（标题摘要）---
    ts_list = list(title_summaries)
    for i in tqdm(range(0, len(ts_list), BATCH_SIZE), desc="Storing title summaries"):
        ts_chroma.add_texts(texts=ts_list[i : i + BATCH_SIZE])
    logger.info(f"{len(ts_list)} title summaries stored")

    # --- 写入 chroma（chunks）---
    for i in tqdm(range(0, len(content_list), BATCH_SIZE), desc="Storing chunks"):
        chroma.add_texts(
            texts=content_list[i : i + BATCH_SIZE],
            metadatas=metadata_list[i : i + BATCH_SIZE],
            ids=doc_id_list[i : i + BATCH_SIZE],
        )
    logger.info(f"{len(content_list)} chunks stored in '{collection_name}'")

    # --- 建立 BM25 索引 ---
    if not args.no_bm25:
        bm25_dir = os.path.join(persist_dir, "bm25_index", collection_name)
        build_bm25_index(chroma, bm25_dir)


if __name__ == "__main__":
    main()

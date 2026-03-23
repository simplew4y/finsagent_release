"""
Step 2: 将 TextIn OCR 结果切分为 chunks
读取 *_textin.json，按标点分割 + 字数控制，输出 *_chunks.json。

输出格式兼容 src/load_data.py：
  [
    { "start": 1, "end": <max_page>, "date_published": "<date>" },  // header
    { "content": "...", "page_number": 3, "bundle_id": "...", "title_summary": "..." },
    ...
  ]

用法:
    python step2_chunk.py <input_dir> --config <config.yaml> [--date 2025-01-01]
"""

import argparse
import json
import os
import re
import sys
import yaml
from pathlib import Path
from datetime import date

STEP1_SUFFIX = "_textin.json"
STEP2_SUFFIX = "_chunks.json"

# 中英文句子结束标点（匹配标点本身，split 后标点保留在前句末尾）
SENT_END = re.compile(r'(?<=[。！？!?])|(?<=\.)\s+')


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_sentences(text: str) -> list[str]:
    """按句子结束标点切分，保留标点在前句末尾。"""
    parts = SENT_END.split(text)
    return [p for p in parts if p.strip()]


def merge_into_chunks(sentences: list[str], chunk_size: int, overlap: int) -> list[str]:
    """
    将句子列表合并为目标字数的 chunks。
    overlap: 每个 chunk 结尾处重复进入下一个 chunk 的字符数。
    """
    chunks = []
    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) <= chunk_size:
            buf += sent
        else:
            if buf:
                chunks.append(buf)
            # 用 overlap 个字符作为下一个 chunk 的开头
            if overlap > 0 and len(buf) >= overlap:
                buf = buf[-overlap:] + sent
            else:
                buf = sent
    if buf.strip():
        chunks.append(buf)
    return chunks


def extract_detail_items(textin_result: dict) -> list[dict]:
    """
    从 TextIn 返回的 JSON 中提取 detail 字段（段落列表）。
    支持 auto/scan/parse 模式（有 detail）和 lite/vlm 模式（有 elements）。
    返回列表，每项: { "type": str, "text": str, "page_id": int }
    """
    result = textin_result.get("result", {})

    # auto/scan/parse 模式
    if "detail" in result:
        items = []
        for d in result["detail"]:
            items.append({
                "type": d.get("type", "paragraph"),
                "sub_type": d.get("sub_type", ""),
                "text": d.get("text", "").strip(),
                "page_id": d.get("page_id", 1),
                "outline_level": d.get("outline_level", -1),
            })
        return items

    # lite/vlm 模式
    if "elements" in result:
        items = []
        for e in result.get("elements", []):
            items.append({
                "type": e.get("type", "NarrativeText"),
                "sub_type": e.get("metadata", {}).get("sub_type", ""),
                "text": e.get("text", "").strip(),
                "page_id": e.get("metadata", {}).get("page_number", 1),
                "outline_level": e.get("metadata", {}).get("category_depth", -1),
            })
        return items

    return []


def build_chunks(items: list[dict], chunk_size: int, overlap: int, filename_stem: str) -> list[dict]:
    """
    将 detail 条目转换为 chunk 列表。
    - 标题（text_title / Title / outline_level >= 0）作为 title_summary 附到后续 chunks
    - 表格整体作为一个 chunk（不切分）
    - 其余文本按句子合并到 chunk_size 左右
    """
    chunks = []
    current_title = ""
    # 同一标题下的 chunks 共享 bundle_id
    bundle_counter = 0
    bundle_id = f"{filename_stem}_b{bundle_counter}"

    text_buf: list[str] = []   # 待合并的句子
    page_buf: list[int] = []   # 对应页码

    def flush_text_buf():
        nonlocal text_buf, page_buf
        if not text_buf:
            return
        merged = merge_into_chunks(text_buf, chunk_size, overlap)
        page = page_buf[0] if page_buf else 1
        for c in merged:
            if c.strip():
                chunks.append({
                    "content": c.strip(),
                    "page_number": page,
                    "bundle_id": bundle_id,
                    "title_summary": current_title,
                })
        text_buf = []
        page_buf = []

    for item in items:
        text = item["text"]
        if not text:
            continue

        itype = item["type"]
        sub_type = item["sub_type"]
        page = item["page_id"]
        is_title = (
            sub_type in ("text_title",)
            or itype in ("Title",)
            or item["outline_level"] >= 0
        )
        is_table = itype in ("table", "Table")

        if is_title:
            flush_text_buf()
            current_title = text
            bundle_counter += 1
            bundle_id = f"{filename_stem}_b{bundle_counter}"
            continue

        if is_table:
            flush_text_buf()
            chunks.append({
                "content": text,
                "page_number": page,
                "bundle_id": bundle_id,
                "title_summary": current_title,
            })
            continue

        # 普通文本：拆成句子缓冲
        sents = split_sentences(text)
        text_buf.extend(sents)
        page_buf.extend([page] * len(sents))

    flush_text_buf()
    return chunks


def process_file(textin_path: Path, chunk_size: int, overlap: int, pub_date: str, overwrite: bool) -> bool:
    stem = textin_path.name[: -len(STEP1_SUFFIX)]  # 去掉 _textin.json
    out_path = textin_path.parent / (stem + STEP2_SUFFIX)

    if out_path.exists() and not overwrite:
        print(f"  [skip] {out_path.name} already exists")
        return True

    print(f"  [chunk] {textin_path.name} ...", end="", flush=True)
    try:
        with open(textin_path, "r", encoding="utf-8") as f:
            textin_data = json.load(f)
    except Exception as e:
        print(f" ERROR reading: {e}")
        return False

    if textin_data.get("code") != 200:
        print(f" ERROR: TextIn returned code={textin_data.get('code')}")
        return False

    items = extract_detail_items(textin_data)
    if not items:
        print(" WARN: no content items found")

    chunks = build_chunks(items, chunk_size, overlap, stem)

    max_page = max((c["page_number"] for c in chunks), default=1)
    output = [{"start": 1, "end": max_page, "date_published": pub_date}] + chunks

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f" {len(chunks)} chunks -> {out_path.name}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Step 2: Chunking")
    parser.add_argument("input_dir", help="目录，包含 *_textin.json 文件")
    parser.add_argument("--config", default="config/production.yaml", help="配置文件路径")
    parser.add_argument("--date", default=str(date.today()), help="date_published，格式 YYYY-MM-DD（默认今天）")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    args = parser.parse_args()

    config = load_config(args.config)
    chunk_size = int(config.get("chunk_size", 512))
    overlap = int(config.get("chunk_overlap", 50))

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"ERROR: {input_dir} is not a directory")
        sys.exit(1)

    files = sorted(input_dir.glob(f"*{STEP1_SUFFIX}"))
    print(f"Found {len(files)} *{STEP1_SUFFIX} file(s) in {input_dir}")

    ok = fail = 0
    for f in files:
        if process_file(f, chunk_size, overlap, args.date, args.overwrite):
            ok += 1
        else:
            fail += 1

    print(f"\nDone: {ok} succeeded, {fail} failed")


if __name__ == "__main__":
    main()

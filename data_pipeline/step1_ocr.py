"""
Step 1: PDF/文档 OCR
使用 TextIn xParse API 将文档解析为结构化 JSON。

输入: 一个目录，包含 PDF 或其他支持的文档文件
输出: 同目录下每个文件对应的 <filename>_textin.json

用法:
    python step1_ocr.py <input_dir> --config <config.yaml>
"""

import argparse
import json
import os
import sys
import time
import yaml
import requests
from pathlib import Path

SUPPORTED_EXTS = (
    ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp",
    ".doc", ".docx", ".html", ".mhtml",
    ".xls", ".xlsx", ".csv",
    ".ppt", ".pptx", ".txt", ".ofd", ".rtf",
)

STEP1_SUFFIX = "_textin.json"


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def call_textin(file_path: str, app_id: str, secret_code: str, url: str, options: dict) -> dict:
    with open(file_path, "rb") as f:
        data = f.read()

    headers = {
        "x-ti-app-id": app_id,
        "x-ti-secret-code": secret_code,
        "Content-Type": "application/octet-stream",
    }

    resp = requests.post(url, params=options, headers=headers, data=data, timeout=300)
    resp.raise_for_status()
    return resp.json()


def process_file(file_path: Path, app_id: str, secret_code: str, url: str, options: dict, overwrite: bool) -> bool:
    out_path = file_path.parent / (file_path.stem + STEP1_SUFFIX)

    if out_path.exists() and not overwrite:
        print(f"  [skip] {out_path.name} already exists")
        return True

    print(f"  [ocr ] {file_path.name} ...", end="", flush=True)
    t0 = time.time()
    try:
        result = call_textin(str(file_path), app_id, secret_code, url, options)
    except Exception as e:
        print(f" ERROR: {e}")
        return False

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    elapsed = time.time() - t0
    print(f" done ({elapsed:.1f}s) -> {out_path.name}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Step 1: TextIn OCR")
    parser.add_argument("input_dir", help="目录，包含要解析的文档文件")
    parser.add_argument("--config", default="config/production.yaml", help="配置文件路径")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件")
    args = parser.parse_args()

    config = load_config(args.config)
    app_id = config["textin_app_id"]
    secret_code = config["textin_secret_code"]
    url = config.get("textin_url", "https://api.textin.com/ai/service/v1/pdf_to_markdown")
    options = {str(k): str(v) for k, v in config.get("textin_options", {}).items()}

    if not app_id or not secret_code:
        print("ERROR: textin_app_id / textin_secret_code not set in config")
        sys.exit(1)

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"ERROR: {input_dir} is not a directory")
        sys.exit(1)

    files = [f for f in sorted(input_dir.iterdir()) if f.suffix.lower() in SUPPORTED_EXTS]
    print(f"Found {len(files)} file(s) in {input_dir}")

    ok = fail = 0
    for f in files:
        if process_file(f, app_id, secret_code, url, options, args.overwrite):
            ok += 1
        else:
            fail += 1

    print(f"\nDone: {ok} succeeded, {fail} failed")


if __name__ == "__main__":
    main()

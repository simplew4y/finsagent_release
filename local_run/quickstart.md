# 本地数据入库快速上手指南

本文档记录了将 `NASDAQ_AAPL_2023.pdf` 完整写入本地 Chroma 向量数据库的全流程，基于实际运行验证。

---

## 环境信息

| 项目 | 值 |
|---|---|
| Python | 3.11.15 |
| 包管理 | uv 0.10.11 |
| Embedding | text-embedding-3-large（API） |
| 向量库 | Chroma（本地 SQLite） |

---

## 目录结构

运行前后的文件布局：

```
FinSagent/
├── .venv/                          # uv 创建的虚拟环境
├── local_run/
│   ├── config.yaml                 # 本地配置文件
│   ├── docs/
│   │   ├── NASDAQ_AAPL_2023.pdf        # 原始文档
│   │   ├── NASDAQ_AAPL_2023_textin.json    # Step 1 输出
│   │   └── NASDAQ_AAPL_2023_chunks.json    # Step 2 输出
│   └── chroma_db/
│       ├── chroma/chroma.sqlite3       # 主文本向量库
│       └── ts_chroma/chroma.sqlite3    # 标题摘要向量库
└── data_pipeline/
    ├── step1_ocr.py
    ├── step2_chunk.py
    └── step3_load.py
```

---

## 完整步骤

以下所有命令均在 `FinSagent/` 根目录下执行。

### 0. 创建虚拟环境并安装依赖

```bash
uv venv .venv --python 3.11

uv pip install --python .venv/bin/python \
    pyyaml requests tqdm \
    langchain-openai langchain-chroma langchain-core \
    "httpx[socks]"
```

> `httpx[socks]` 是必须的，langchain-openai 在有系统代理时依赖它。

---

### 1. 准备目录和配置文件

```bash
mkdir -p local_run/docs local_run/chroma_db
cp docs/NASDAQ_AAPL_2023.pdf local_run/docs/
```

创建 `local_run/config.yaml`：

```yaml
persist_directory: "/home/user/project/FinSagent/local_run/chroma_db"

# Embedding API
embeddings_base_url: "https://az.gptplus5.com/v1"
embeddings_api_key: "<your-api-key>"
embeddings_model_name: "text-embedding-3-large"

# TextIn xParse
textin_app_id: "<your-textin-app-id>"
textin_secret_code: "<your-textin-secret-code>"
textin_url: "https://api.textin.com/ai/service/v1/pdf_to_markdown"
textin_options:
  dpi: 144
  parse_mode: "auto"
  table_flavor: "html"
  get_image: "none"
  markdown_details: 1

# Chunking
chunk_size: 512
chunk_overlap: 50
```

---

### 2. Step 1：OCR（PDF → JSON）

```bash
.venv/bin/python data_pipeline/step1_ocr.py \
    local_run/docs \
    --config local_run/config.yaml
```

**输出：**
```
Found 1 file(s) in local_run/docs
  [ocr ] NASDAQ_AAPL_2023.pdf ... done (8.4s) -> NASDAQ_AAPL_2023_textin.json
Done: 1 succeeded, 0 failed
```

产物：`local_run/docs/NASDAQ_AAPL_2023_textin.json`

---

### 3. Step 2：分 Chunk（JSON → Chunks）

```bash
.venv/bin/python data_pipeline/step2_chunk.py \
    local_run/docs \
    --config local_run/config.yaml \
    --date 2023-12-31
```

`--date` 为文档的发布日期，格式 `YYYY-MM-DD`，用于检索时的时间加权。

**输出：**
```
Found 1 *_textin.json file(s) in local_run/docs
  [chunk] NASDAQ_AAPL_2023_textin.json ... 719 chunks -> NASDAQ_AAPL_2023_chunks.json
Done: 1 succeeded, 0 failed
```

产物：`local_run/docs/NASDAQ_AAPL_2023_chunks.json`

---

### 4. Step 3：写入 Chroma（Chunks → 向量库）

```bash
.venv/bin/python data_pipeline/step3_load.py \
    local_run/docs \
    --collection aapl \
    --config local_run/config.yaml \
    --no-bm25
```

`--collection` 是 Chroma collection 名称，可自定义。
`--no-bm25` 跳过 BM25 索引构建（BM25 依赖 `src/` 下的模块，单独使用 pipeline 时可加此参数）。

**输出：**
```
Embedding model: text-embedding-3-large via https://az.gptplus5.com/v1
Collections reset: aapl, ts_aapl
Found 1 *_chunks.json file(s)
  NASDAQ_AAPL_2023_chunks.json: 719 chunks
Total unique chunks: 707
Storing title summaries: 100%|██████████| 2/2
190 title summaries stored
Storing chunks: 100%|██████████| 8/8
707 chunks stored in 'aapl'
```

产物：
- `local_run/chroma_db/chroma/chroma.sqlite3`（主文本向量库）
- `local_run/chroma_db/ts_chroma/chroma.sqlite3`（标题摘要向量库）

总大小：18MB

---

## 数据统计

| 指标 | 值 |
|---|---|
| 原始 PDF 页数 | 80 页 |
| OCR 耗时 | 8.4 秒 |
| 原始 chunk 数 | 719 |
| 去重后 chunk 数 | 707 |
| 标题摘要数 | 190 |
| Embedding 批次（100 条/批） | 8 批 |
| Embedding 总耗时 | 约 30 秒 |
| 最终数据库大小 | 18 MB |

---

## 注意事项

- 已处理过的文件默认跳过（Step 1 / Step 2），重跑加 `--overwrite`
- Step 3 每次运行会清空并重建 collection，不做增量追加
- 多个文档可以直接放在同一目录，三个脚本会批量处理所有文件

# 数据处理完整链路：文档 → 向量数据库

## 总览

```
原始文档（PDF / Word / Excel 等）
        │
        ▼  Step 1: OCR（TextIn xParse API）
        *_textin.json
        │
        ▼  Step 2: 分 Chunk
        *_chunks.json
        │
        ▼  Step 3: 写入向量库
        chroma + ts_chroma + bm25_index

```

每个步骤通过文件后缀（`_textin.json` → `_chunks.json`）标识进度，可以单独重跑任意步骤。

---

## Step 1：OCR（`data_pipeline/step1_ocr.py`）

**做什么：** 调用 TextIn xParse API，将文档解析为结构化 JSON。

**输入：** 一个目录，包含任意支持格式的文档文件（PDF、Word、Excel、图片等）。

**输出：** 同目录下，每个文档对应一个 `<filename>_textin.json`，内容为 TextIn API 的完整返回（包含段落列表、表格、页码等结构化信息）。

**关键逻辑：**
- 已处理过的文件默认跳过，除非指定覆盖
- API 参数（分辨率、解析模式、表格格式等）在 config 中统一配置

---

## Step 2：分 Chunk（`data_pipeline/step2_chunk.py`）

**做什么：** 将 TextIn 解析结果按语义切分为适合检索的文本块（chunk）。

**输入：** 目录下所有 `*_textin.json` 文件。

**输出：** 每个文件对应一个 `<filename>_chunks.json`，格式兼容向量库写入脚本，包含一个 header（页码范围、发布日期）和若干 chunk 条目（文本内容、页码、所属标题、bundle 分组）。

**关键逻辑：**
- **标题**：识别为章节标题，不作为 chunk 写入，而是作为 `title_summary` 附到后续所有 chunk，同一标题下的 chunk 共享同一个 `bundle_id`（检索时整组取回）
- **表格**：整体作为一个 chunk，不切分
- **普通文本**：先按句子结束标点（`。！？!?.`）切成句子，再将句子合并到目标字数（`chunk_size`，config 可配），相邻 chunk 有一定字符重叠（`chunk_overlap`，config 可配）以避免语义截断

---

## Step 3：写入向量库（`data_pipeline/step3_load.py`）

**做什么：** 将 chunk 向量化后写入 Chroma 数据库，并建立 BM25 关键词索引。

**输入：** 目录下所有 `*_chunks.json` 文件，以及目标 collection 名称。

**输出：** 三个持久化索引：
- `chroma`：主文本向量库，存储完整 chunk 内容和全量 metadata（含 prev/next chunk 链接）
- `ts_chroma`：标题摘要向量库，存储去重后的 `title_summary` 字符串
- `bm25_index`：关键词稀疏索引，基于 BM25 算法

**关键逻辑：**
- Embedding 通过 API 调用（OpenAI 兼容接口），模型和地址在 config 中配置，不加载本地模型
- 跨文件按内容哈希去重，同一内容出现在多个文件时保留 `date_published` 最新的版本
- 同文件内相邻 chunk 之间设置 `prev_chunk_id` / `next_chunk_id` 链接，检索时支持上下文扩展
- 写入前清空旧 collection，保证数据干净

---

## 配置项索引

| 配置项 | 用于哪个步骤 |
|---|---|
| `textin_app_id` / `textin_secret_code` | Step 1 |
| `textin_url` / `textin_options` | Step 1 |
| `chunk_size` / `chunk_overlap` | Step 2 |
| `embeddings_base_url` / `embeddings_api_key` / `embeddings_model_name` | Step 3 |
| `persist_directory` | Step 3 |

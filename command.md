# 项目指令汇总

## 环境

```bash
conda activate lotusenv
```

## 运行

```bash
# 单次问答测试（hardcode: config/production.yaml，模式默认 quick，可改为 planning）
python simple_qa_test.py

# 批量问答评测（hardcode: config/production.yaml，结果输出到 ./results/agent_answer.json）
python test/batch_qa_test.py
```

## 部署

```bash
# 生产启动（host=0.0.0.0, port=6008, workers=1）
cd deploy && bash start.sh

# 开发模式（host=0.0.0.0, port=8000, --reload）
cd deploy && python app.py

# 等价的 uvicorn 指令（生产）
uvicorn app:app --host 0.0.0.0 --port 6008 --workers 1 --log-level info --access-log --loop asyncio
```

## 数据处理管道

```bash
# 处理表格数据（遍历 BASE_DIR 下所有 6K_* 子目录）
cd data_pipeline && bash run_process_table.sh

# 脚本内部等价的 python 调用（主要参数）
python3 process_table.py <input_dir> \
    --tencent-api-key <KEY> \
    --tencent-base-url https://api.lkeam.cloud.tencent.com/v1 \
    --claude-model claude-sonnet-4-20250514 \
    --tencent-model deepseek-v3.1-terminus \
    -w 3 \
    --rpm 50 \
    --context-window 3 \
    --save-interval 1 \
    [--anthropic-api-key <KEY>] \
    [-o <output.json>]
```

## 依赖安装

```bash
pip install langgraph==0.2.0 --break-system-packages
pip install langchain-core==0.3.0 --break-system-packages
```

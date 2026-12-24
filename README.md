# LangChain SQL Agent

用自然语言查询 SQLite 数据库的只读 SQL Agent，基于 LangChain `create_agent` 和 DeepSeek。

## 快速开始

```bash
python3 -m venv venv && source venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
export DEEPSEEK_API_KEY=...

python main.py shop.db "消费最高的五位客户是谁？"
```

输出包含 Agent 执行过的 SQL 和最终回答；加 `--verbose` 查看每一步。

不写问题则进入连续对话，可以接着上一个回答追问，按 Ctrl-D 退出：

```
$ python main.py shop.db
> 二月的销售额是多少？
> 那上个月呢？
```

对话只保存在内存里，退出即清空。每次追问都会带上之前的全部内容，换话题时重新启动可以节省 token。

### 业务说明

字段含义、单位、统计口径这类信息表结构里没有，模型只能猜。可以写成一个 UTF-8 文本文件：

```
orders.status：1 已支付，2 已退款，3 已取消
orders.amount 的单位是分，回答时换算成元
销售额只统计已支付订单
```

```bash
python main.py shop.db "销售额是多少？" --notes notes.md
```

说明会随每次请求发送给 DeepSeek，写必要的内容即可。

### 在代码中使用


```python
from sql_agent import build_agent

agent = build_agent("shop.db", notes="销售额只统计已支付订单")  # notes 可省略
result = agent.invoke({"messages": [("user", "消费最高的五位客户是谁？")]})
print(result["messages"][-1].text)
```

## 工作方式

Agent 有两个工具：`sql_db_schema`（表结构与样例行）和 `sql_db_query`（只读查询）。

- 写入、`ATTACH` 和会改设置的 `PRAGMA` 由 SQLite 直接拒绝，不依赖提示词。
- 每次查询最多返回约 20000 字符、单个字段 2000 字符，最长执行 30 秒。
- 每个问题（包括每次追问）最多调用模型 15 次。

以上限制和模型名都在 `config.py` 中调整。查询到的数据会发送给 DeepSeek。

## 项目结构

```
├── main.py             # 命令行工具
├── sql_agent.py        # Agent、工具与 DeepSeek 接入
├── config.py           # 模型、限制与评估参数
├── evaluate_sql.py     # SQL 正确率评估（BIRD Mini-Dev）
├── evaluate.py         # 文档问答评估入口
├── runner.py           # 评估流程：建库 → 检索 → 打分 → 报告
├── run_<dataset>.py    # 各数据集的表结构、加载与提示词
├── metrics.py          # F1 / Recall / LLM 评审 Accuracy
├── token_tracker.py    # token 与耗时统计
└── tests/              # 单元测试
```

## 测试

```bash
pip install pytest
pytest          # 不联网，不需要 API key
```

## 评估：写 SQL 的正确率

使用 [BIRD Mini-Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev) 2026 版（500 题、11 个数据库，CC BY-SA 4.0）。先下载数据（压缩包 800 MB，数据库解压后 1.4 GB）：

```bash
mkdir -p data/bird/databases
curl -L -o data/bird/mini_dev_sqlite.jsonl https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/main/data/mini_dev_sqlite.jsonl
curl -o data/bird/minidev.zip https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip
unzip -j data/bird/minidev.zip 'minidev/MINIDEV/dev_databases/*.sqlite' -d data/bird/databases
```

不要用 BIRD 的 `dev.zip`：其中部分数据库内容不同，会让几道题的标准答案为空。

```bash
python evaluate_sql.py --sample-size 10                 # 题目自带的提示作为业务说明传入
python evaluate_sql.py --sample-size 10 --no-evidence   # 同样的题，不传提示
```

指标 EX：Agent 的 SQL 与标准 SQL 返回的行集合相同才算对（与 BIRD 一致，不比较行的顺序和重复次数）。API 报错的题不计分，单独计数。

## 评估：文档问答

在 6 个问答数据集上评估 Agent，在仓库根目录运行：

```bash
git submodule update --init
python evaluate.py --sample-size 5                 # 每个数据集 5 题
python evaluate.py --dataset locomo --full         # 单个数据集全量
python evaluate.py --mode per-question             # 只载入与问题相关的文档
```

结果保存在 `results/`，评估用的数据库保留在 `data/`，可以直接用 `main.py` 查询。HotpotQA 与 CLAPNQ 的提示词不透露答案所在的文章或段落。

### 数据集

| 数据集 | 可评估问题数 | 说明 |
|---|---|---|
| LoCoMo | 1540 | 多轮长对话；不含 adversarial 类与无答案问题 |
| SyllabusQA | 4358 | 课程大纲（test + train + val）；不含无答案问题 |
| FinanceBench | 150 | SEC 财报 PDF |
| QASPER | 4639 | NLP 论文（test + train + validation）；不含无答案问题 |
| CLAPNQ | 2254 | Wikipedia 段落长答案（train + dev 的 answerable 子集） |
| HotpotQA (small) | 100 | 多跳问答，991 篇文章 |

### 指标

| 指标 | 说明 |
|---|---|
| F1 | 预测与标准答案的 token 级 F1，多个标准答案取最大值 |
| Recall | 证据在某一条 SQL 查询结果中的命中率；没有查询结果时为 0 |
| Accuracy | LLM 评审得分 / 4（LoCoMo 为 0 或 4，其余为 0–4） |
| Retrieve | 每题平均耗时与 token（DeepSeek 返回的实际用量，含推理与缓存命中） |
| Failures | `agent_error`：API 报错，不计入任何平均值；`judge_error`：评审失败，只从 Accuracy 中剔除；`call_limit`：达到调用上限，按答错正常计分 |

### 新增数据集

新建 `run_<name>.py` 并导出 `DATASET = Dataset(name, schema, load, breakdowns)`，再把 `<name>` 加入 `evaluate.py` 的 `DATASETS`。

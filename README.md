# LangChain SQL Agent

用自然语言查询 SQLite、PostgreSQL 和 MySQL 的只读 SQL Agent，基于 LangChain `create_agent` 和 DeepSeek。

## 快速开始

```bash
python3 -m venv venv && source venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
export DEEPSEEK_API_KEY=...

python main.py shop.db "消费最高的五位客户是谁？"
```

每条 SQL 执行时就会显示出来，最后是回答。

不写问题则进入连续对话，可以接着上一个回答追问，按 Ctrl-C 停止当前回答，按 Ctrl-D 退出：

```
$ python main.py shop.db
> 二月的销售额是多少？
> 那上个月呢？
```

对话只保存在内存里，退出即清空。每次追问都会带上之前的全部内容，换话题时重新启动可以节省 token。

### 连接 PostgreSQL 和 MySQL

把文件路径换成连接地址：

```bash
python main.py postgresql://user:password@host:5432/shop "消费最高的五位客户是谁？"
python main.py mysql://user:password@host:3306/shop
```

- 密码里的特殊字符要做 URL 编码，例如 `@` 写成 `%40`。不想让密码留在命令历史里，可以先存入环境变量，再用 `"$DATABASE_URL"` 传入。
- PostgreSQL 会列出所有有权限读取的 schema；MySQL 只读取地址里指定的那个库。
- **请使用只读账号。** 工具已强制只读，但拦不住数据库函数的副作用，例如管理员账号可以调用 `pg_terminate_backend()` 断开别人的连接。
- 用 PostgreSQL 14、19 和 MySQL 8.0、9.7 测试过；不支持 MariaDB。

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

- 只读由数据库强制执行，不依赖提示词：SQLite 以只读方式打开，并拒绝 `ATTACH` 等语句；PostgreSQL 和 MySQL 使用只读事务，且只接受单条 `SELECT`。
- 每次查询最多返回约 20000 字符、单个字段 2000 字符，最长执行 30 秒。
- 每个问题（包括每次追问）最多调用模型 15 次。
- “今天”“上个月”按运行本工具的电脑的日期和时区计算，不用数据库的时钟。

以上限制和模型名都在 `config.py` 中调整。查询到的数据会发送给 DeepSeek。

## 项目结构

```
├── main.py             # 命令行工具
├── sql_agent.py        # Agent、工具与 DeepSeek 接入
├── databases.py        # SQLite / PostgreSQL / MySQL 的只读访问
├── config.py           # 模型、限制与评估参数
├── evaluate_sql.py     # SQL 正确率评估（BIRD Mini-Dev）
└── tests/              # 单元测试
```

## 测试

```bash
pip install pytest
pytest          # 不联网，不需要 API key
```

PostgreSQL 和 MySQL 的测试需要真实服务，默认跳过。运行时提供可以建表的测试账号（测试只创建并删除 `agent_test` 开头的对象）：

```bash
TEST_POSTGRES_URL=postgresql://... TEST_MYSQL_URL=mysql://... pytest
```

## 评估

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

指标 EX：Agent 的 SQL 与标准 SQL 返回的行集合相同才算对（与 BIRD 一致，不比较行的顺序和重复次数）。API 报错或标准 SQL 无法执行的题不计分，单独计数（`not_scored`）。

## 许可证

[MIT](LICENSE)

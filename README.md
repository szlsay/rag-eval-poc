# RAG + 评测 POC｜企业文档知识库（可审计、带评测、数据不出域）

> 一个**能跑、能测、能讲清楚**的企业 RAG 最小可用样本：混合检索 + 抽取式回答 + 引用溯源 + 部门权限过滤 + 40 条分层评测集。
> 全本地推理（Ollama），零外部 API，业务数据不出域。适合电力/政企/运营商文档知识库场景的 POC 演示与方案论证。

---

## 一、它解决什么问题

大多数 RAG Demo 停在"能回答"，但客户真正问的是三件事：

| 客户的问题 | 本项目的回答 |
|---|---|
| 效果好不好？拿什么测？ | **40 条分层评测集**，跑出召回/关键词/引用/拒答四个数字，含失败样例 |
| 答错了怎么办？会不会编？ | **抽取式回答**：答案摘自原文、零幻觉、带来源文件名 + 段号 |
| 数据能不能不出域？部门能隔离吗？ | **全本地 Ollama 推理**，零 API；`dept` 参数做部门级文档过滤 |

这不是"又一个聊天机器人"，而是一个**可验收的交付样件**——把 RAG 从"演示玩具"变成"能写进合同附件"的东西。

---

## 二、实测指标（本机实跑，数字真实）

环境：Mac mini M2 / 16GB / Python 3.13 / Ollama 0.5.7 CLI / ChromaDB / nomic-embed-text + qwen2.5:0.5b

| 指标 | 数值 |
|---|---|
| 评测集规模 | **40 条**（基础 24 / 进阶 7 / 难题 4 / 应拒答 5） |
| 召回命中率 | 97% |
| 答案关键词命中率 | 89%（基础 100%、进阶 100%、难题 0%） |
| 引用可追溯率 | 97% |
| 无答案拒答正确率 | **100%** |

> **难题层 0% 是刻意保留的**：跨文档比较推理、多行综合、口语化简问——这些是抽取式方案的能力边界，也是升级到 Agent 编排的切入点。评测的价值是画出边界，不是假装满分。详见 [`outputs/eval_report.md`](outputs/eval_report.md)。

---

## 三、架构与关键决策

```
文档 → 切片(带 source/dept 元数据) → Ollama 向量化 → ChromaDB
                                                        ↓
问题 → 向量召回 Top10 → 中文 BM25 打分 → 加权融合(0.7/0.3) → 抽取原句 + 来源
```

| 决策 | 原因 |
|---|---|
| **抽取式回答**（默认） | 小模型自由生成会把"重大"答成"严重"；摘原文零幻觉、可审计 |
| **混合检索**（BM25 主导） | 英文优化向量模型中文排序错；字符级 BM25 无需分词、区分度高 |
| **BM25 准入阈值 3.0** | 无关问题 ≤1.67、正常 ≥7.67，用它判"有没有答案"比向量距离稳 |
| **主文档优先** | 只从第一名文档抽答案，防止跨文档背景行蹭词混入 |
| **不用 LangChain / Docker** | 依赖最少最稳，16GB 机器轻松跑 |

关键源码：`hybrid.py`（BM25 + 抽取）、`query.py`（检索融合 + 权限过滤）、`evaluate.py`（分层评测）。

---

## 四、快速开始

### 0. 前置条件

- macOS / Linux，Python 3.10+（含 3.13）
- 磁盘 ≥ 2GB（两个小模型共约 670MB）
- 国内网络建议配置 pip 镜像

### 1. 安装 Ollama 并启动（命令行版更稳）

```bash
# 方式 A：官网安装 https://ollama.com
# 方式 B：Linux 直接 curl -fsSL https://ollama.com/install.sh | sh

# 启动服务
ollama serve
```

> 新版 macOS GUI 版在某些环境后台服务不稳定；如遇问题可用 0.5.7 命令行版，原生 `serve` 更可靠。

### 2. 拉两个小模型

```bash
ollama pull nomic-embed-text   # 向量模型，274MB
ollama pull qwen2.5:0.5b       # 生成模型，397MB（默认不用，留作对照）
```

### 3. 安装 Python 依赖

```bash
uv venv --python 3.13 && source .venv/bin/activate
uv pip install -r requirements.txt \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --index-strategy unsafe-best-match
```

### 4. 三步跑通

```bash
# Step 1 文档入库（切片 + 向量化 + 存 ChromaDB）
python ingest.py

# Step 2 问答演示
python query.py "配电线路的常规巡检周期是多久？"
python query.py "绝缘子破损缺陷等级" 客服部   # 部门权限过滤演示

# Step 3 跑 40 条评测，生成报告
python evaluate.py
# → outputs/eval_report.md
```

预期：第一条问题答案直接摘自《电力设备巡检规范》，标注来源；客服部查运检部文档会被正确过滤；评测报告含 4 条失败样例。

---

## 五、目录结构

```
rag-eval-poc/
├── config.py              # 全局配置（模型、切片、阈值，一处改）
├── embedder.py            # Ollama embedding 封装
├── ingest.py              # Step1 文档入库
├── query.py               # Step2 问答（混合检索+引用溯源+权限过滤）
├── hybrid.py              # BM25 + 抽取式回答核心
├── evaluate.py            # Step3 分层评测
├── requirements.txt
├── data/
│   ├── docs/              # 自建脱敏样例文档（2 份）
│   └── eval_set.json      # 40 条评测集
└── outputs/
    └── eval_report.md     # 实跑评测报告（含失败样例）
```

---

## 六、脱敏声明

- 样例文档为**按公开规范风格自建的脱敏内容**，不含任何真实客户数据；
- 评测集为手写问答对，无真实业务问答；
- 代码中不含硬编码路径、密钥、账号信息。

替换为自己的数据时：把文档放进 `data/docs/`，按 `data/eval_set.json` 的格式写评测集，重跑 Step1→Step3 即可。生产环境请把 BM25 索引持久化、按语义/标题切片、接入人工复核。

---

## 七、License

MIT —— 可自由用于学习、商用、二次开发，欢迎 Star 和提 Issue。

作者：小沈曰（沈先生）｜14 年全栈 · 电力/政企/运营商 AI 落地 · 腾讯 FDE / PMP
CSDN：szlsay.blog.csdn.net｜博客园：cnblogs.com/szlsay｜GitHub：github.com/szlsay

"""
RAG POC 全局配置
改这里就能切换模型 / 调整切片策略，不用动业务代码。
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
DB_DIR = PROJECT_ROOT / "chroma_db"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Ollama 模型：小模型优先（下载快、够用；16GB 内存轻松跑）
# nomic-embed-text 274MB 向量 + qwen2.5:0.5b 400MB 生成
# 如需更强效果可改回 bge-m3 / qwen2.5:3b（但要多下几分钟）
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:0.5b"

# Ollama 服务地址（本机）
OLLAMA_HOST = "http://127.0.0.1:11434"

# 切片参数
CHUNK_SIZE = 420       # 每片约 420 字符（实测 260 会把"线下缴费渠道"整行切断，导致答案残缺）
CHUNK_OVERLAP = 60     # 重叠 60 字符，避免切断语义

# 检索参数
TOP_K = 4              # 最终返回条数
RECALL_CANDIDATES = 10 # 向量先召回这么多候选，再用中文 BM25 重排（修复中文排序错的问题）
# nomic-embed-text 余弦相似度偏低（相关约 0.15~0.35）。此阈值只做"召回门槛"，
# 真正的"有没有答案"由抽取式回答判断是否摘到相关原句，不靠分数硬判。
SIMILARITY_THRESHOLD = 0.10

# 回答模式：extract=抽取原文（默认，零幻觉）｜generate=交给 0.5b 生成（弱，仅对照）
# 实测 0.5b 模型会把检索到的正确答案误答成"未找到"，故默认抽取。
ANSWER_MODE = "extract"

# BM25 准入门槛：问题与知识库的最高关键词匹配分低于此值即判"无答案"（防幻觉）。
# 实测无关问题≤1.67、正常问题≥7.67，取 3.0 留足安全边际。
BM25_MIN_SCORE = 3.0

# 向量库集合名（改数据后需重建）
COLLECTION_NAME = "power_kb"

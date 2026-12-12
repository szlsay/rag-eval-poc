"""
混合检索 + 抽取式回答（零下载，纯 Python）

解决实测暴露的两个问题：
1) nomic-embed-text 是英文优化模型，中文语义排序错（电费文档排在巡检文档前面）
   → 用字符级 BM25 关键词检索，在 query.py 中与向量检索加权融合（BM25 主导），纠正排序
2) qwen2.5:0.5b 生成太弱，检索对了却答"未找到"
   → 抽取式回答：直接从命中片段摘出与问题最相关的原句，稳定、准确、可审计

字符级 bigram 让中文无需 jieba 分词也能做关键词匹配，零外部依赖。
"""
import re
import math
from collections import Counter


def tokenize(text: str) -> list[str]:
    """中文按 2-gram 切，英文/数字按词切。例：配电线路 → 配电/电线/线路。"""
    tokens = []
    for seg in re.findall(r"[\u4e00-\u9fa5]+", text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    tokens.extend(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    return tokens


class BM25:
    """轻量 BM25，对小知识库足够。生产环境应预建索引并持久化。"""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokenize(t) for t in texts]
        self.n = max(len(self.docs), 1)
        self.avgdl = sum(len(d) for d in self.docs) / self.n or 1.0
        self.tf = [Counter(d) for d in self.docs]
        self.df = Counter()
        for d in self.docs:
            for tok in set(d):
                self.df[tok] += 1
        self.k1, self.b = k1, b

    def score(self, query: str, idx: int) -> float:
        q_toks = tokenize(query)
        doc_tf = self.tf[idx]
        dl = len(self.docs[idx])
        total = 0.0
        for tok in q_toks:
            if tok not in doc_tf:
                continue
            idf = math.log(1 + (self.n - self.df[tok] + 0.5) / (self.df[tok] + 0.5))
            tf = doc_tf[tok]
            total += idf * tf * (self.k1 + 1) / (
                tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            )
        return total

    def rank(self, query: str, n: int | None = None) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, i)) for i in range(self.n)]
        scored = [x for x in scored if x[1] > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:n] if n else scored


# 范围/简介类行不是"答案"，含这些句式就跳过（避免"本规范适用于…"混进答案）
_SCOPE_LINE = re.compile(
    r"^(本规范|本知识库|本文档|本制度|本文件|适用于|该规范|该文件)"
    r"|适用于.{0,40}(工作|范围|本节|本规范)"
)

def extract_answer(question: str, hits: list[dict], max_lines: int = 2) -> str | None:
    """
    从命中片段抽取与问题最相关的知识行作为答案。
    文档是"每行一条知识"结构，按行抽（不按标点切，避免把答案要点切断）。
    两轮筛选：① 过滤范围/简介行 ② 含数字量词的答案行优先。
    返回 None 表示没有相关行 —— 上层据此正确拒答。
    """
    q_toks = set(tokenize(question))
    # 收集所有候选行，再用行级 BM25 排序（稀有词权重高，比 overlap 计数准）
    line_pool = []
    for h in hits:
        for raw in h["text"].split("\n"):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            line = re.sub(r"\*\*", "", line)
            line = re.sub(r"^[\-\*•]\s*", "", line)
            line = re.sub(r"^\d+[\.、]\s*", "", line).strip()
            if len(line) < 8:
                continue
            if _SCOPE_LINE.search(line):
                continue
            overlap = len(q_toks & set(tokenize(line)))
            if overlap < 1:
                continue
            line_pool.append({
                "overlap": overlap,
                "chunk": h["chunk"],
                "source": h["source"],
                "text": line,
            })
    if not line_pool:
        return None

    # 行级 BM25：让与问题最匹配的行自然排前，不依赖"是否含数字"这种粗暴启发式
    line_bm25 = BM25([p["text"] for p in line_pool])
    for i, p in enumerate(line_pool):
        p["rank_score"] = line_bm25.score(question, i)
    # 排序：BM25 分数 > 重叠数 > 文档顺序
    candidates = line_pool
    candidates.sort(key=lambda x: (-x["rank_score"], -x["overlap"], x["chunk"]))
    # 主文档优先：第一名答案行所属的文档作为主文档，只抽它的行。
    # 理由：实测跨文档背景（电费"阶梯电价"行蹭到"巡检"问题）会混进答案，
    # 但真正的答案几乎总在同一份文档里。枚举题（线上/线下渠道）两行同文档，不受影响。
    main_doc = candidates[0]["source"]
    seen = set()
    picked = []
    for c in candidates:
        if c["source"] != main_doc:
            continue  # 跨文档行跳过（跨文档比较题属已知短板，接受）
        if c["text"] in seen:
            continue
        seen.add(c["text"])
        picked.append(c)
        if len(picked) >= max_lines:
            break

    answer_lines = [p["text"] for p in picked]
    sources = []
    for p in picked:
        tag = f"[{p['source']}（第{p['chunk']}段）]"
        if tag not in sources:
            sources.append(tag)

    answer = "\n".join(answer_lines)
    answer += "\n\n参考来源：" + "、".join(sources)
    return answer

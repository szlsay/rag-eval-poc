"""
Step 2: 检索问答（混合检索 + 引用溯源 + 权限过滤 + 阈值拒答）

修复记录（2026-12-11）：
- 原版只用向量检索，nomic-embed-text 中文排序错（电费文档排在巡检文档前）
  → 改为向量召回候选 + 中文 BM25 加权重排（BM25 0.7 / 向量 0.3），纠正排序
- 原版把命中片段丢给 0.5b 生成，模型弱导致"命中却答未找到"
  → 改为抽取式回答（摘原文，零幻觉），生成模型退为可选对照
"""
import sys
import json
import urllib.request
import chromadb
from chromadb.config import Settings
import config
from embedder import embed
from hybrid import BM25, extract_answer


def get_collection():
    client = chromadb.PersistentClient(
        path=str(config.DB_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_collection(config.COLLECTION_NAME)


def retrieve(question: str, dept: str | None = None, top_k: int = None):
    """
    混合检索：
    1) 向量召回 RECALL_CANDIDATES 条（放宽，先把候选捞全）
    2) 对候选做中文 BM25 打分
    3) 加权融合（BM25 0.7 / 向量 0.3）→ 取 top_k
    dept 参数做权限过滤：None=不过滤，传值=只看该部门+公开文档。
    """
    top_k = top_k or config.TOP_K
    candidates = getattr(config, "RECALL_CANDIDATES", 10)
    qv = embed([question])[0]
    col = get_collection()

    where = None
    if dept:
        where = {"$or": [{"dept": {"$eq": dept}}, {"dept": {"$eq": "公开"}}]}

    kwargs = dict(query_embeddings=[qv], n_results=candidates,
                  include=["documents", "metadatas", "distances"])
    if where:
        kwargs["where"] = where
    res = col.query(**kwargs)

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    if not docs:
        return []

    # 向量命中先按 id 建索引（用 chunk_id 拼出来，与入库一致）
    v_ids = [f"{m['source']}::chunk{m['chunk_index']}" for m in metas]
    v_rank = list(range(len(docs)))  # ChromaDB 已按相似度排好

    # BM25 在候选集上打分（只在召回的候选里排，成本极低）
    bm25 = BM25(docs)
    kw_ranked = bm25.rank(question)
    k_ids = [v_ids[i] for i, _ in kw_ranked]
    k_scores = [s for _, s in kw_ranked]
    k_set = set(k_ids)
    # 没被 BM25 命中的候选给 0 分，参与融合时自然沉底
    kw_by_id = {v_ids[i]: bm25.score(question, i) for i in range(len(docs))}

    # 向量分数（1 - 距离）
    v_scores = [1 - d for d in dists]

    # 加权融合：BM25 主导（0.7），向量辅助（0.3）
    # 只把 BM25 命中过的文档纳入，防止无关文档靠向量分混入
    cand_ids = [hid for hid in v_ids if hid in k_set]
    fused_scores = {hid: kw_by_id[hid] for hid in cand_ids}
    kmax = max(fused_scores.values()) if fused_scores else 1.0
    vmax = max(v_scores) if v_scores and max(v_scores) > 0 else 1.0
    final = []
    for hid in cand_ids:
        kw_n = fused_scores[hid] / kmax if kmax > 0 else 0
        v_n = (v_scores[v_ids.index(hid)] / vmax) if vmax > 0 else 0
        final.append((hid, 0.7 * kw_n + 0.3 * v_n))
    final.sort(key=lambda x: -x[1])

    fused_by_id = dict(final)
    id_to_hit = {}
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        id_to_hit[v_ids[i]] = {
            "text": doc, "source": meta["source"], "dept": meta["dept"],
            "chunk": meta["chunk_index"],
            "score": round(fused_by_id.get(v_ids[i], 1 - dist), 4),  # 展示用：融合匹配分（与排序同口径）
            "vec_score": round(1 - dist, 4),  # 诊断用：向量原始分
        }

    # 准入判断：BM25 最高原始分必须过线，防止无关问题被强行抽取（防幻觉）。
    # 实测：无关问题 BM25≤1.67（团建/食堂/股票代码），正常问题≥7.67，阈值 3.0 安全。
    # 不再用向量距离卡阈值——ChromaDB 默认平方欧氏距离，1-dist 数值不稳定，
    # 会误杀正确文档（实测 Q10"85℃告警"在 p2 的 1-dist 仅 0.0038）。
    bm_max = max(kw_by_id.values()) if kw_by_id else 0.0
    if bm_max < getattr(config, "BM25_MIN_SCORE", 3.0):
        return []

    hits = []
    for hid, fused in final:
        if fused <= 0:
            continue
        hits.append(id_to_hit[hid])
        if len(hits) >= top_k:
            break
    return hits


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[资料{i+1}] 来源：{h['source']}（第{h['chunk']}段）\n{h['text']}"
        for i, h in enumerate(hits)
    )
    return f"""你是一个企业知识库助手。严格根据下面提供的资料回答问题，不要编造资料之外的内容。

资料：
{context}

问题：{question}

要求：
1. 只基于资料回答；资料没有的信息，直接说"知识库中未找到相关内容"。
2. 回答末尾用"参考来源："列出你用到的资料编号和文件名。
"""


def generate(question: str, hits: list[dict]) -> str:
    """生成模式（默认不启用；0.5b 模型弱，仅作对照演示）。"""
    prompt = build_prompt(question, hits)
    payload = json.dumps({
        "model": config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{config.OLLAMA_HOST}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["response"].strip()


def answer(question: str, dept: str | None = None):
    hits = retrieve(question, dept=dept)
    if not hits:
        return {"answer": "知识库中未找到相关内容（相似度低于阈值）。",
                "sources": [], "hit_count": 0, "mode": "无命中"}

    mode = getattr(config, "ANSWER_MODE", "extract")
    if mode == "generate":
        ans = generate(question, hits)
        return {"answer": ans, "sources": hits, "hit_count": len(hits), "mode": "生成"}

    # 抽取式（默认）：从命中片段摘原句，摘不到才判无答案
    ans = extract_answer(question, hits)
    if ans is None:
        return {"answer": "知识库中未找到相关内容（命中片段不含问题相关句子）。",
                "sources": hits, "hit_count": len(hits), "mode": "抽取-无相关句"}
    return {"answer": ans, "sources": hits, "hit_count": len(hits), "mode": "抽取"}


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "电力设备巡检的周期是多久？"
    dept = sys.argv[2] if len(sys.argv) > 2 else None
    r = answer(q, dept)
    print(f"\n❓ 问题：{q}")
    if dept:
        print(f"🔒 权限过滤：{dept}")
    print(f"\n💬 回答（{r['mode']}）：\n{r['answer']}")
    print(f"\n📚 命中 {r['hit_count']} 条资料（匹配分=BM25与向量融合，已按此排序）：")
    for s in r["sources"]:
        print(f"   - {s['source']} 第{s['chunk']}段 [{s['dept']}] 匹配分{s['score']}")

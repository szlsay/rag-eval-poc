"""
Step 1: 文档入库
读取 data/docs 下的 .md/.txt 文档 → 切片 → 向量化 → 存入 ChromaDB
关键点：每个切片都带 source(文件名) + dept(权限) 元数据，为"引用溯源"和"权限过滤"打基础。
"""
import re
from pathlib import Path
import chromadb
from chromadb.config import Settings
import config
from embedder import embed


def load_docs(docs_dir: Path):
    """读取目录下所有 md/txt，返回 [(文件名, 全文), ...]"""
    docs = []
    for f in sorted(docs_dir.glob("*")):
        if f.suffix.lower() in (".md", ".txt"):
            docs.append((f.name, f.read_text(encoding="utf-8")))
    return docs


def guess_dept(filename: str) -> str:
    """从文件名猜所属部门（演示权限过滤用）。实际项目应从元数据或目录读。"""
    name = filename.lower()
    if "巡检" in name or "运维" in name:
        return "运检部"
    if "客服" in name or "电费" in name:
        return "客服部"
    return "公开"


def split_text(text: str, size: int, overlap: int):
    """按字符切片，带重叠。生产环境建议按语义/标题切，这里够用。"""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def main():
    docs = load_docs(config.DOCS_DIR)
    if not docs:
        raise SystemExit(f"❌ {config.DOCS_DIR} 下没有 md/txt 文档，请先放样例文档")

    # 1) 切片 + 元数据
    ids, texts, metas = [], [], []
    for fname, content in docs:
        dept = guess_dept(fname)
        for i, chunk in enumerate(split_text(content, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            chunk_id = f"{fname}::chunk{i}"
            ids.append(chunk_id)
            texts.append(chunk)
            metas.append({
                "source": fname,          # 引用溯源：回答时标注来自哪个文件
                "dept": dept,             # 权限过滤：按部门隔离
                "chunk_index": i,
            })

    print(f"📄 文档 {len(docs)} 个 → 切片 {len(texts)} 条，开始向量化...")
    vectors = embed(texts)

    # 2) 存入 ChromaDB
    client = chromadb.PersistentClient(
        path=str(config.DB_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    # 重建集合，避免重复入库
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION_NAME)
    col.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)

    print(f"✅ 入库完成：{col.count()} 条切片 → {config.DB_DIR}")
    print(f"   部门分布：{sorted(set(m['dept'] for m in metas))}")


if __name__ == "__main__":
    main()

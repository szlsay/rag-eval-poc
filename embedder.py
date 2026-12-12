"""
Embedder：调用 Ollama 本地 embedding 接口（默认 nomic-embed-text，见 config.py）。
用官方 REST API，不依赖第三方 SDK，减少环境坑。
"""
import urllib.request
import json
import config


def embed(texts: list[str]) -> list[list[float]]:
    """把一批文本转成向量。texts 可以是 1 条或多条。"""
    payload = json.dumps({
        "model": config.EMBED_MODEL,
        "input": texts,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{config.OLLAMA_HOST}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["embeddings"]


if __name__ == "__main__":
    v = embed(["测试文本：电力设备巡检规范"])
    print(f"向量维度：{len(v[0])}｜前5维：{[round(x, 4) for x in v[0][:5]]}")

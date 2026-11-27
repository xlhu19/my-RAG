# -*- coding: utf-8 -*-
"""个人知识库问答：加载本地索引 -> 向量检索 -> 智谱 glm-4-flash 生成回答"""
import json, os, sys, time
import numpy as np
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, "config.json"), encoding="utf-8"))
API_BASE = CFG.get("base_url", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
STORE = os.path.join(BASE, CFG["store_dir"])

SYSTEM = (
    "你是一个严谨的个人文档知识库助手。请只根据提供的资料片段回答问题；"
    "资料中没有相关内容就明确说\"资料中未找到\"。回答末尾列出引用的文档名和页码。"
)


def load_store():
    vectors = np.load(os.path.join(STORE, "vectors.npy"))
    chunks = [json.loads(l) for l in open(os.path.join(STORE, "chunks.jsonl"), encoding="utf-8")]
    return vectors, chunks


def embed(text):
    headers = {"Authorization": "Bearer " + CFG["api_key"]}
    payload = {"model": CFG["embedding_model"], "input": [text]}
    if CFG.get("embedding_dimensions"):
        payload["dimensions"] = CFG["embedding_dimensions"]
    for attempt in range(6):
        r = requests.post(API_BASE + "/embeddings", headers=headers, timeout=60, json=payload)
        if r.status_code == 429:
            wait = 10 * (attempt + 1)
            print(f"[限流，{wait}s 后重试]", file=sys.stderr)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return np.array(r.json()["data"][0]["embedding"], dtype=np.float32)
    raise RuntimeError("Embedding 持续限流，请稍后重试或升级智谱并发配额")


def _fp(text):
    """文本指纹：去空白后取前 100 字，用于识别内容雷同的块"""
    return "".join(text.split())[:100]


def search(query, vectors, chunks, top_k):
    q = embed(query)
    q /= np.linalg.norm(q) + 1e-9
    v = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)
    sims = v @ q
    order = np.argsort(-sims)
    # 多取候选，再按「文本指纹 + 单文件上限 2 块」做去重和多样性筛选
    picked, seen_fp, per_file = [], set(), {}
    for i in order:
        if len(picked) >= top_k:
            break
        c = chunks[int(i)]
        fp = _fp(c["text"])
        if fp in seen_fp:
            continue
        fname = os.path.basename(c["meta"]["rel"])
        if per_file.get(fname, 0) >= 2:
            continue
        seen_fp.add(fp)
        per_file[fname] = per_file.get(fname, 0) + 1
        picked.append((float(sims[i]), c))
    return picked


def chat(question, hits):
    context = "\n\n---\n\n".join(
        f"[片段{i+1}] 来源: {h[1]['meta']['rel']}"
        + (f" 第{h[1]['meta']['page']}页/张" if h[1]["meta"]["page"] else "")
        + f"\n{h[1]['text']}"
        for i, h in enumerate(hits))
    headers = {"Authorization": "Bearer " + CFG["api_key"]}
    r = requests.post(API_BASE + "/chat/completions", headers=headers, timeout=120, json={
        "model": CFG["chat_model"],
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"参考资料：\n{context}\n\n问题：{question}"},
        ],
        "temperature": 0.3,
    })
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def ask_once(q, vectors, chunks):
    hits = search(q, vectors, chunks, CFG["top_k"])
    print(chat(q, hits) + "\n")
    print("引用来源:")
    for i, (s, c) in enumerate(hits):
        pg = f" 第{c['meta']['page']}页" if c["meta"]["page"] else ""
        print(f"  [{i+1}] {c['meta']['rel']}{pg}  (相关度 {s:.2f})")


def main():
    if not os.path.exists(os.path.join(STORE, "vectors.npy")):
        sys.exit("索引不存在，请先运行: python ingest.py")
    vectors, chunks = load_store()
    # 单次提问模式: python query.py "问题"
    if len(sys.argv) > 1:
        ask_once(" ".join(sys.argv[1:]), vectors, chunks)
        return
    print(f"知识库已加载: {len(chunks)} 个片段。输入问题开始问答，输入 q 退出。\n")
    while True:
        try:
            q = input("你问> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("q", "quit", "exit", "退出"):
            break
        ask_once(q, vectors, chunks)
        print()


if __name__ == "__main__":
    main()

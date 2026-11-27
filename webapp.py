# -*- coding: utf-8 -*-
"""个人知识库 Web 界面：Flask 后端 + 单页聊天前端
启动: python webapp.py  ->  http://localhost:8500
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flask import Flask, request, jsonify, send_from_directory

import query as rag

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = rag.CFG

app = Flask(__name__, static_folder=os.path.join(BASE, "web"), static_url_path="")

print("正在加载知识库索引...")
VECTORS, CHUNKS = rag.load_store()
print(f"知识库就绪: {len(CHUNKS)} 个片段")


@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE, "web"), "index.html")


@app.route("/api/stats")
def stats():
    cats = {}
    for c in CHUNKS:
        cat = c["meta"].get("category", "未分类")
        cats[cat] = cats.get(cat, 0) + 1
    return jsonify({"chunks": len(CHUNKS), "categories": cats,
                    "chat_model": CFG["chat_model"], "embedding_model": CFG["embedding_model"]})


@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True)
    q = (data.get("question") or "").strip()
    if not q:
        return jsonify({"error": "问题不能为空"}), 400
    try:
        hits = rag.search(q, VECTORS, CHUNKS, CFG["top_k"])
        answer = rag.chat(q, hits)
        sources = [{
            "rel": c["meta"]["rel"],
            "page": c["meta"].get("page") or 0,
            "score": round(s, 3),
        } for s, c in hits]
        return jsonify({"answer": answer, "sources": sources})
    except Exception as e:
        return jsonify({"error": f"处理失败: {e}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8500, debug=False)

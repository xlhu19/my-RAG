# -*- coding: utf-8 -*-
"""文档入库：解析 PDF/Word/PPT -> 分块 -> 向量化 -> 保存本地索引
兼容任意 OpenAI 协议后端（智谱 / 阿里百炼 / 硅基流动 / vLLM），改 config.json 即可
"""
import json, os, sys, time, hashlib
import numpy as np
import fitz  # PyMuPDF
import docx
import pptx
import requests

_OCR = None

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, "config.json"), encoding="utf-8"))
API_BASE = CFG.get("base_url", "https://open.bigmodel.cn/api/paas/v4").rstrip("/")
BATCH = CFG.get("embedding_batch", 16)
DOCS = [".pdf", ".docx", ".pptx", ".doc"]


def embed_texts(texts):
    """OpenAI 兼容 /embeddings 接口，按 embedding_batch 分批 + 限流退避"""
    headers = {"Authorization": "Bearer " + CFG["api_key"]}
    out = []
    total = (len(texts) + BATCH - 1) // BATCH
    for bi, i in enumerate(range(0, len(texts), BATCH)):
        batch = texts[i:i + BATCH]
        for attempt in range(8):
            try:
                payload = {"model": CFG["embedding_model"], "input": batch}
                if CFG.get("embedding_dimensions"):
                    payload["dimensions"] = CFG["embedding_dimensions"]
                r = requests.post(API_BASE + "/embeddings", headers=headers, timeout=60, json=payload)
                if r.status_code == 429:
                    wait = 10 * (attempt + 1)
                    print(f"\n  限流(429)，等待 {wait}s 后重试...")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                data = r.json()["data"]
                out.extend([d["embedding"] for d in sorted(data, key=lambda x: x["index"])])
                break
            except requests.HTTPError as e:
                if attempt == 7:
                    raise RuntimeError(f"Embedding 批次 {bi+1}/{total} 失败: {e}")
                time.sleep(3 * (attempt + 1))
            except Exception as e:
                if attempt == 7:
                    raise RuntimeError(f"Embedding 批次 {bi+1}/{total} 失败: {e}")
                time.sleep(2 ** attempt)
        if (bi + 1) % 20 == 0:
            print(f"  向量化进度 {i + len(batch)}/{len(texts)}")
        if i + BATCH < len(texts):
            time.sleep(0.2)
    return np.array(out, dtype=np.float32)


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def _ocr_page(page):
    """把 PDF 页渲染成图片后本地 OCR"""
    pix = page.get_pixmap(dpi=200)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]
    result, _ = _get_ocr()(img)
    if not result:
        return ""
    return "\n".join(line[1] for line in result)


def parse_pdf(path):
    """返回 [(页码, 文本)]；enable_ocr=true 时无文字层的页走本地 OCR，否则跳过"""
    chunks, ocr_pages, skipped = [], 0, 0
    use_ocr = CFG.get("enable_ocr", False)
    doc = fitz.open(path)
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) < 20:
            if use_ocr:
                try:
                    ocr_text = _ocr_page(page)
                    if len(ocr_text) > len(text):
                        text = ocr_text
                        ocr_pages += 1
                except Exception:
                    pass
            elif CFG.get("skip_no_text", True):
                skipped += 1
                continue
        if text:
            chunks.append((i + 1, text))
    doc.close()
    return chunks, ocr_pages, skipped


def parse_docx(path):
    d = docx.Document(path)
    parts = []
    for p in d.paragraphs:
        t = p.text.strip()
        if t:
            parts.append(t)
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return [(0, "\n".join(parts))] if parts else []


def parse_pptx(path):
    try:
        prs = pptx.Presentation(path)
    except Exception as e:
        # WPS 常见问题：扩展名 .pptx 但内容其实是 docx，自动改用 Word 解析
        if "wordprocessingml" in str(e):
            return parse_docx(path)
        raise
    out = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = "".join(run.text for run in para.runs).strip()
                    if t:
                        texts.append(t)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        texts.append(" | ".join(cells))
        if texts:
            out.append((i + 1, "\n".join(texts)))
    return out


def make_chunks(unit_texts, meta_base, chunk_size):
    """把 (页码, 文本) 列表按 chunk_size 聚合成块"""
    result = []
    for page_no, text in unit_texts:
        paras = [p.strip() for p in text.split("\n") if p.strip()]
        buf = ""
        for p in paras:
            if len(buf) + len(p) + 1 > chunk_size and buf:
                result.append((page_no, buf))
                buf = p
            else:
                buf = (buf + "\n" + p) if buf else p
        if buf:
            result.append((page_no, buf))
    return [{"meta": dict(meta_base, page=pg), "text": txt} for pg, txt in result]


def scan_files(doc_dir):
    """扫描文档目录，返回 {rel: {"path","ext","md5"}}；按内容哈希去重（同内容副本只保留第一份）"""
    out, seen_hash = {}, {}
    for root, _, names in os.walk(doc_dir):
        for n in names:
            if n.startswith((".~", "~$")):  # WPS/Office 临时锁文件
                continue
            fp = os.path.join(root, n)
            ext = os.path.splitext(n)[1].lower()
            if ext not in DOCS:
                continue
            try:
                fh = hashlib.md5(open(fp, "rb").read()).hexdigest()
            except Exception:
                fh = "unreadable"
            rel = os.path.relpath(fp, doc_dir)
            if fh in seen_hash and fh != "unreadable":
                continue  # 内容与已有文件完全相同，跳过副本
            seen_hash[fh] = rel
            out[rel] = {"path": fp, "ext": ext, "md5": fh}
    return out


def parse_one(fp, ext, meta_base):
    """解析单个文档，返回 (chunks, ocr_pages, no_text_pages)"""
    if ext == ".pdf":
        units, ocr_pages, skipped = parse_pdf(fp)
        return make_chunks(units, meta_base, CFG["chunk_size"]), ocr_pages, skipped
    if ext == ".docx":
        return make_chunks(parse_docx(fp), meta_base, CFG["chunk_size"]), 0, 0
    if ext == ".pptx":
        return make_chunks(parse_pptx(fp), meta_base, CFG["chunk_size"]), 0, 0
    return None, 0, 0  # .doc 等不支持


def save_index(store_dir, chunks, vectors):
    os.makedirs(store_dir, exist_ok=True)
    np.save(os.path.join(store_dir, "vectors.npy"), vectors)
    with open(os.path.join(store_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_index(store_dir):
    vpath, cpath = (os.path.join(store_dir, f) for f in ("vectors.npy", "chunks.jsonl"))
    if not (os.path.exists(vpath) and os.path.exists(cpath)):
        return None, None
    vectors = np.load(vpath)
    chunks = [json.loads(l) for l in open(cpath, encoding="utf-8")]
    return vectors, chunks


def full_rebuild(doc_dir, store_dir, files_map):
    all_chunks, stats, skipped_no_text = [], {}, {}
    for i, (rel, info) in enumerate(sorted(files_map.items())):
        meta_base = {"path": info["path"], "rel": rel,
                     "category": rel.split(os.sep)[0], "type": info["ext"][1:]}
        try:
            chunks, _, skipped = parse_one(info["path"], info["ext"], meta_base)
            if chunks is None:
                stats[rel] = "跳过：旧版 .doc 格式，建议另存为 .docx"
                continue
            if skipped:
                skipped_no_text[rel] = skipped
            all_chunks.extend(chunks)
            stats[rel] = f"{len(chunks)} 块"
        except Exception as e:
            stats[rel] = f"失败: {e}"
        if (i + 1) % 20 == 0:
            print(f"  已解析 {i + 1}/{len(files_map)}")

    ok = [v for v in stats.values() if not v.startswith(("失败", "跳过"))]
    print(f"\n解析完成: 成功 {len(ok)} 份, 共 {len(all_chunks)} 个文本块")
    print(f"开始向量化入库（{CFG['embedding_model']} @ {API_BASE}）...")
    vectors = embed_texts([c["text"] for c in all_chunks])
    save_index(store_dir, all_chunks, vectors)
    report(stats, skipped_no_text, {})
    return len(all_chunks)


def incremental_update(doc_dir, store_dir, files_map):
    """只解析新增/修改的文件，未变化的直接复用旧向量"""
    vectors_old, chunks_old = load_index(store_dir)
    if vectors_old is None:
        print("[增量] 尚无索引，转为全量重建")
        return full_rebuild(doc_dir, store_dir, files_map)

    fpath = os.path.join(store_dir, "files.json")
    recorded = {}
    if os.path.exists(fpath):
        recorded = json.load(open(fpath, encoding="utf-8"))
    else:
        # 首次增量：从现有索引反推每个文件的 MD5，之后即可精确比对
        for c in chunks_old:
            rel, path = c["meta"]["rel"], c["meta"]["path"]
            if rel in recorded or not os.path.exists(path):
                continue
            try:
                recorded[rel] = hashlib.md5(open(path, "rb").read()).hexdigest()
            except Exception:
                recorded[rel] = "unreadable"
        json.dump(recorded, open(fpath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    added = [r for r, v in files_map.items() if r not in recorded]
    changed = [r for r, v in files_map.items() if r in recorded and v["md5"] != recorded[r]]
    removed = [r for r in recorded if r not in files_map]
    unchanged = [r for r in files_map if r in recorded and files_map[r]["md5"] == recorded[r]]

    if not added and not changed and not removed:
        print(f"[增量] 无变化：{len(unchanged)} 份文档均未更新，索引保持不变")
        return len(chunks_old)

    print(f"[增量] 新增 {len(added)} / 修改 {len(changed)} / 删除 {len(removed)} / 未变 {len(unchanged)}")

    # 保留未变化文件的旧向量
    keep_idx = [i for i, c in enumerate(chunks_old) if c["meta"]["rel"] in unchanged]
    keep_chunks = [chunks_old[i] for i in keep_idx]
    keep_vectors = vectors_old[keep_idx] if keep_idx else np.zeros((0, vectors_old.shape[1]), dtype=np.float32)

    # 解析并嵌入新增 + 修改的文件
    new_chunks, skipped_no_text, stats = [], {}, {}
    for rel in sorted(added + changed):
        info = files_map[rel]
        meta_base = {"path": info["path"], "rel": rel,
                     "category": rel.split(os.sep)[0], "type": info["ext"][1:]}
        try:
            chunks, _, skipped = parse_one(info["path"], info["ext"], meta_base)
            if chunks is None:
                stats[rel] = "跳过：旧版 .doc 格式"
                continue
            if skipped:
                skipped_no_text[rel] = skipped
            new_chunks.extend(chunks)
            stats[rel] = f"{len(chunks)} 块"
        except Exception as e:
            stats[rel] = f"失败: {e}"

    if new_chunks:
        print(f"向量化 {len(new_chunks)} 个新文本块...")
        new_vectors = embed_texts([c["text"] for c in new_chunks])
        vectors = np.vstack([keep_vectors, new_vectors]) if len(keep_vectors) else new_vectors
    else:
        vectors = keep_vectors
    chunks = keep_chunks + new_chunks
    save_index(store_dir, chunks, vectors)
    report(stats, skipped_no_text, removed)
    return len(chunks)


def report(stats, skipped_no_text, removed):
    if removed:
        print(f"\n[提示] 已从索引移除 {len(removed)} 份文件：")
        for k in removed[:10]:
            print(f"  - {k}")
    if skipped_no_text:
        print(f"\n[提示] {len(skipped_no_text)} 份 PDF 含无文字页（扫描件），已按配置跳过：")
        for k, v in list(skipped_no_text.items())[:15]:
            print(f"  - {k} (跳过 {v} 页)")
    fails = {k: v for k, v in stats.items() if v.startswith(("失败", "跳过"))}
    if fails:
        print(f"\n[提示] {len(fails)} 份文件处理异常：")
        for k, v in fails.items():
            print(f"  - {k}: {v}")


def main():
    if "api_key" not in CFG or not CFG["api_key"] or "填入" in CFG["api_key"]:
        sys.exit("请先在 config.json 里填入 API Key")
    doc_dir = CFG["doc_dir"]
    store_dir = os.path.join(BASE, CFG["store_dir"])
    files_map = scan_files(doc_dir)
    print(f"扫描到 {len(files_map)} 份文档（已按内容去重）")
    if "--full" in sys.argv:
        print("[全量重建模式]")
        n = full_rebuild(doc_dir, store_dir, files_map)
    else:
        n = incremental_update(doc_dir, store_dir, files_map)
    json.dump({r: v["md5"] for r, v in files_map.items()},
              open(os.path.join(store_dir, "files.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"入库完成: 索引共 {n} 个文本块，保存在 {store_dir}")


if __name__ == "__main__":
    main()

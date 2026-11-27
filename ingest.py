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


def main():
    if "api_key" not in CFG or not CFG["api_key"] or "填入" in CFG["api_key"]:
        sys.exit("请先在 config.json 里填入智谱 API Key")
    doc_dir = CFG["doc_dir"]
    all_chunks, stats, scanned_pages, skipped_no_text = [], {}, {}, {}
    files = []
    for root, _, names in os.walk(doc_dir):
        for n in names:
            if n.startswith((".~", "~$")):  # WPS/Office 临时锁文件
                continue
            if os.path.splitext(n)[1].lower() in DOCS:
                files.append(os.path.join(root, n))
    print(f"共发现 {len(files)} 份文档，开始解析...")

    seen_hash = {}
    for idx, fp in enumerate(sorted(files)):
        ext = os.path.splitext(fp)[1].lower()
        rel = os.path.relpath(fp, doc_dir)
        meta_base = {"path": fp, "rel": rel, "category": rel.split(os.sep)[0], "type": ext[1:]}
        # 按文件内容哈希去重（跳过内容完全相同的副本）
        try:
            fh = hashlib.md5(open(fp, "rb").read()).hexdigest()
            if fh in seen_hash:
                stats[rel] = f"跳过：内容与 {os.path.basename(seen_hash[fh])} 重复"
                continue
            seen_hash[fh] = fp
        except Exception:
            pass
        try:
            if ext == ".pdf":
                units, scanned, skipped = parse_pdf(fp)
                if skipped:
                    skipped_no_text[rel] = skipped
            elif ext == ".docx":
                units, scanned = parse_docx(fp), 0
            elif ext == ".pptx":
                units, scanned = parse_pptx(fp), 0
            else:
                stats[rel] = "跳过：旧版 .doc 格式，建议另存为 .docx"
                continue
            n = len(make_chunks(units, meta_base, CFG["chunk_size"]))
            all_chunks.extend(make_chunks(units, meta_base, CFG["chunk_size"]))
            stats[rel] = f"{n} 块"
        except Exception as e:
            stats[rel] = f"失败: {e}"
        if (idx + 1) % 20 == 0:
            print(f"  已解析 {idx + 1}/{len(files)}")

    ok = [v for v in stats.values() if not v.startswith(("失败", "跳过"))]
    print(f"\n解析完成: 成功 {len(ok)} 份, 共 {len(all_chunks)} 个文本块")

    print(f"开始向量化入库（{CFG['embedding_model']} @ {API_BASE}）...")
    vectors = embed_texts([c["text"] for c in all_chunks])
    store_dir = os.path.join(BASE, CFG["store_dir"])
    os.makedirs(store_dir, exist_ok=True)
    np.save(os.path.join(store_dir, "vectors.npy"), vectors)
    with open(os.path.join(store_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"入库完成: 索引保存在 {store_dir}")
    if scanned_pages:
        print(f"\n[提示] {len(scanned_pages)} 份 PDF 含扫描页，已通过本地 OCR 识别文字：")
        for k, v in list(scanned_pages.items())[:10]:
            print(f"  - {k} (OCR {v} 页)")
    if skipped_no_text:
        print(f"\n[提示] {len(skipped_no_text)} 份 PDF 含无文字页（扫描件），已按配置跳过：")
        for k, v in list(skipped_no_text.items())[:15]:
            print(f"  - {k} (跳过 {v} 页)")
    fails = {k: v for k, v in stats.items() if v.startswith(("失败", "跳过"))}
    if fails:
        print(f"\n[提示] {len(fails)} 份文件处理异常：")
        for k, v in fails.items():
            print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()

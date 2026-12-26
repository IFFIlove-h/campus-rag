import re
import json
from pathlib import Path
from pypdf import PdfReader


def read_pdf_pages(path):
    reader = PdfReader(path)
    pages = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        # 从这里开始需要缩进在 for 循环内部：
        text = remove_header_footer(text)
        pages.append({
            "page": page_index,
            "text": text,
        })
    return pages


def remove_header_footer(text):
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        # 掉页眉：包含“本科生奖学金评定手册”和“第X页”
        if "本科生奖学金评定手册" in s and ("第" in s and "页" in s):
            continue
        # ... 后续代码
        if s.startswith("第") and s.endswith("页") and len(s) <= 6:
            continue
        cleaned.append(s)
    return "\n".join(cleaned)

def merge_paragraphs(pages, file_name):
    """把每页的碎行合并成段落。简单规则：空行分段；没有空行时按页拼。"""
    paragraphs = []
    for p in pages:
        raw_lines = [line.strip() for line in p["text"].splitlines()]
        current = []
        para_index = 0

        for line in raw_lines:
            if not line:
                if current:
                    para_index += 1
                    paragraphs.append({
                        "file": file_name,
                        "page": p["page"],
                        "para_no": para_index,
                        "text": "".join(current)
                    })
                    current = []
            else:
                current.append(line)

        if current:
            para_index += 1
            paragraphs.append({
                "file": file_name,
                "page": p["page"],
                "para_no": para_index,
                "text": "".join(current)
            })

    return paragraphs


def split_by_length(text, chunk_size=300, overlap=50):
    """按固定字数切分，带重叠。"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def make_chunks(paragraphs, chunk_size=300, overlap=50):
    chunks = []
    chunk_id = 0
    for para in paragraphs:
        pieces = split_by_length(para["text"], chunk_size, overlap)
        for piece in pieces:
            chunk_id += 1
            chunks.append({
                "chunk_id": chunk_id,
                "file": para["file"],
                "page": para["page"],
                "para_no": para["para_no"],
                "text": piece
            })
    return chunks


def split_by_article(paragraphs):
    chunks = []
    chunk_id = 0

    for para in paragraphs:
        text = para["text"]
        matches = list(re.finditer(r"(第[一二三四五六七八九十百]+条)", text))

        if not matches:
            chunk_id += 1
            chunks.append({
                "chunk_id": chunk_id,
                "file": para["file"],
                "page": para["page"],
                "para_no": para["para_no"],
                "text": text
            })
            continue

        if matches[0].start() > 0:
            chunk_id += 1
            chunks.append({
                "chunk_id": chunk_id,
                "file": para["file"],
                "page": para["page"],
                "para_no": para["para_no"],
                "text": text[:matches[0].start()].strip()
            })

        for i, m in enumerate(matches):
            start = m.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            piece = text[start:end].strip()
            if piece:
                chunk_id += 1
                chunks.append({
                    "chunk_id": chunk_id,
                    "file": para["file"],
                    "page": para["page"],
                    "para_no": para["para_no"],
                    "text": piece
                })

    return chunks

def save_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


pdf_path = "data/handbook.pdf"
file_name = Path(pdf_path).name

pages = read_pdf_pages(pdf_path)
paragraphs = merge_paragraphs(pages, file_name)

# 保留旧版 _nohdr
for size, overlap in [(300, 50)]:
    chunks = make_chunks(paragraphs, chunk_size=size, overlap=overlap)
    out_path = f"parsed/handbook_chunks_{size}_{overlap}_nohdr.jsonl"
    save_jsonl(out_path, chunks)
    print(f"size={size}, overlap={overlap}, chunk数={len(chunks)}, 文件={out_path}")

# 新版本：按条款切分
chunks_by_article = split_by_article(paragraphs)
out_path_article = "parsed/handbook_chunks_by_article.jsonl"
save_jsonl(out_path_article, chunks_by_article)
print(f"按条款切分, chunk数={len(chunks_by_article)}, 文件={out_path_article}")
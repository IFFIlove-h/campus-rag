import json
from pathlib import Path
from pypdf import PdfReader


def read_pdf_pages(path):
    reader = PdfReader(path)
    pages = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({
            "page": page_index,
            "text": text
        })
    return pages


def clean_lines(text):
    result = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            result.append(line)
    return result


def make_records(pages, file_name):
    records = []
    for p in pages:
        lines = clean_lines(p["text"])
        for line_no, line in enumerate(lines, start=1):
            records.append({
                "file": file_name,
                "page": p["page"],
                "line_no": line_no,
                "text": line
            })
    return records


def save_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


pdf_path = "data/school_notice.pdf"
pdf_name = Path(pdf_path).name

pages = read_pdf_pages(pdf_path)
records = make_records(pages, pdf_name)
save_jsonl("parsed/school_notice.jsonl", records)

print("页数:", len(pages))
print("清洗后记录条数:", len(records))
print("前 3 条记录:")
for r in records[:3]:
    print(r)
from pypdf import PdfReader


def read_pdf_pages(path):
    try:
        reader = PdfReader(path)
    except FileNotFoundError:
        print("找不到 PDF 文件:", path)
        return []
    except Exception as e:
        print("打开 PDF 出错:", e)
        return []

    pages = []
    for page_index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({
            "page": page_index,
            "text": text
        })
    return pages


pages = read_pdf_pages("data/handbook.pdf")
print("PDF 一共有几页:", len(pages))

for p in pages[:2]:
    print("=" * 40)
    print("第", p["page"], "页，字符数:", len(p["text"]))
    print(p["text"][:300])
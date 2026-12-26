def read_lines(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().splitlines()
    except FileNotFoundError:
        print("找不到文件:", path)
        return []


def clean_lines(lines):
    result = []
    for line in lines:
        line = line.strip()
        if line:
            result.append(line)
    return result


def make_chunks(lines, file_name):
    chunks = []
    for i, line in enumerate(lines, start=1):
        chunks.append({
            "file": file_name,
            "line_no": i,
            "text": line
        })
    return chunks


def save_text(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


lines = read_lines("data/notice.txt")
lines = clean_lines(lines)
chunks = make_chunks(lines, "notice.txt")

output_lines = [f"{c['file']} 第{c['line_no']}行: {c['text']}" for c in chunks]
save_text("parsed/notice_clean.txt", output_lines)

print("已写入 parsed/notice_clean.txt，共", len(output_lines), "行")
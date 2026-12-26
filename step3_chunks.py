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
        if line == "":
            continue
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


lines = read_lines("data/notice.txt")
lines = clean_lines(lines)
chunks = make_chunks(lines, "notice.txt")

print("清洗后剩下几行:", len(chunks))
for c in chunks:
    print(c)
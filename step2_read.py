def read_lines(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        return content.splitlines()
    except FileNotFoundError:
        print("找不到文件:", path)
        return []


lines = read_lines("data/notice.txt")
print("读到了几行:", len(lines))

for i, line in enumerate(lines, start=1):
    print(i, repr(line))
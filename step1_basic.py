# 1. 变量：给数据起名字
file_name = "notice.txt"
year = 2026

print("文件名:", file_name)
print("年份:", year)

# 2. 列表：按顺序装东西
lines = [
    "关于2026年本科生奖学金评定的通知",
    "一、申请条件",
    "二、时间安排"
]
print("第一行:", lines[0])
print("一共有几行:", len(lines))

# 3. 字典：字段名 -> 值
chunk = {
    "file": "notice.txt",
    "page": 1,
    "college": "教务处",
    "text": "申请截止时间：2026年10月15日。"
}
print("这一段来自哪个文件:", chunk["file"])
print("正文:", chunk["text"])

# 4. 循环 + 判断：一行行处理
for line in lines:
    if line.strip() == "":
        continue
    print("这一行有内容:", line.strip())
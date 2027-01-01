import os
import json
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)
MODEL = os.getenv("LLM_MODEL", "deepseek-chat")


def ask_json(prompt, max_retries=3):
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "你只输出合法 JSON，不要 markdown 代码块，不要解释。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0,
                timeout=30,
                response_format={"type": "json_object"}
            )
            text = response.choices[0].message.content
            return json.loads(text)
        except json.JSONDecodeError as e:
            print(f"第 {attempt} 次 JSON 解析失败: {e}")
            print("原始输出前 100 字:", text[:100])
        except Exception as e:
            print(f"第 {attempt} 次调用失败: {type(e).__name__}: {e}")
        if attempt < max_retries:
            time.sleep(attempt * 2)
    raise RuntimeError("JSON 输出重试全部失败")


if __name__ == "__main__":
    prompt = """根据下面资料回答问题。
资料：[资料1] 申请截止时间为2026年10月15日24:00。
问题：申请截止时间是什么时候？
请输出 JSON：{"answer": "答案", "used_sources": [1]}"""
    result = ask_json(prompt)
    print("解析结果:", result)
    print("answer:", result.get("answer"))
    print("used_sources:", result.get("used_sources"))
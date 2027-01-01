import os
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)
MODEL = os.getenv("LLM_MODEL", "deepseek-chat")


def ask_with_retry(prompt, max_retries=3):
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                timeout=30,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"第 {attempt} 次失败: {type(e).__name__}: {e}")
            if attempt < max_retries:
                wait = attempt * 2
                print(f"等待 {wait} 秒后重试")
                time.sleep(wait)
    raise RuntimeError("重试全部失败")


if __name__ == "__main__":
    answer = ask_with_retry("用一句话解释什么是 RAG")
    print("回答:", answer)
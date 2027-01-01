import os
import asyncio
import time
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)
MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# 限制同时最多 3 个请求，防止限流
semaphore = asyncio.Semaphore(3)


async def ask_one(question):
    async with semaphore:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": question}],
            temperature=0.2,
            timeout=30,
        )
        return response.choices[0].message.content


async def main():
    questions = [
        "用一句话解释 RAG",
        "用一句话解释 Embedding",
        "用一句话解释 Prompt",
        "用一句话解释 Agent",
        "用一句话解释 Top-K 检索",
        "用一句话解释余弦相似度",
    ]

    start = time.time()
    results = await asyncio.gather(*[ask_one(q) for q in questions])
    cost = time.time() - start

    for q, r in zip(questions, results):
        print(f"Q: {q}")
        print(f"A: {r[:60]}")
        print("-" * 40)

    print(f"总耗时: {cost:.2f} 秒")


if __name__ == "__main__":
    asyncio.run(main())
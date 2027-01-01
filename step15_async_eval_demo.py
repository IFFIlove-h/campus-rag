import os
import json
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
semaphore = asyncio.Semaphore(3)


async def ask_json_with_retry(prompt, max_retries=3):
    for attempt in range(1, max_retries + 1):
        try:
            async with semaphore:
                response = await client.chat.completions.create(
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
        except Exception as e:
            print(f"第 {attempt} 次调用失败: {type(e).__name__}: {e}")
        if attempt < max_retries:
            await asyncio.sleep(attempt * 2)
    raise RuntimeError("重试全部失败")


async def main():
    questions = [
        "申请奖学金的基本条件有哪些？",
        "奖学金申请截止时间是什么时候？",
        "综合测评排名要求前多少？",
        "上一学年有挂科记录还能申请吗？",
        "学院拟推荐名单公示不少于几个工作日？",
    ]

    prompts = [
        f"""回答下面问题，并输出 JSON：{{"answer": "答案"}}
问题：{q}"""
        for q in questions
    ]

    start = time.time()
    results = await asyncio.gather(*[ask_json_with_retry(p) for p in prompts])
    cost = time.time() - start

    for q, r in zip(questions, results):
        print(f"Q: {q}")
        print(f"A: {r.get('answer')}")
        print("-" * 40)

    print(f"总耗时: {cost:.2f} 秒")


if __name__ == "__main__":
    asyncio.run(main())
import os
import re
import json
import asyncio
import time
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

VECTOR_PATH = "parsed/handbook_vectors_by_article.npy"
CHUNKS_ORDER_PATH = "parsed/handbook_chunks_order_by_article.jsonl"
QUESTION_PATH = "eval/question.txt"
RESULT_PATH = "eval/results_by_article_async_top5.jsonl"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
semaphore = asyncio.Semaphore(3)

embed_model = SentenceTransformer(MODEL_NAME, local_files_only=True)
vectors = np.load(VECTOR_PATH)
chunks = [
    json.loads(line)
    for line in open(CHUNKS_ORDER_PATH, encoding="utf-8")
    if line.strip()
]


def load_questions(path):
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = re.match(r"\[(.*?)\]\s*(.*?)\s*->\s*(.*)", line)
            if not m:
                continue
            questions.append({
                "type": m.group(1),
                "question": m.group(2),
                "expected": m.group(3)
            })
    return questions


async def rewrite_query(query):
    prompt = f"""你是一个检索查询改写助手。
请把用户问题改写成用于检索《2026年本科生奖学金评定手册》的简短查询。
要求：
1. 保留用户问题里的核心名词；
2. 不要添加手册名称；
3. 不要添加“条款”“程序”“标准”“规定”等泛词；
4. 只输出一行查询词，用空格分隔，不要解释。

用户问题：{query}
"""
    async with semaphore:
        response = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=30,
        )
    return response.choices[0].message.content.strip()


def retrieve_by_vec(query, top_k=5):
    q_vec = embed_model.encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        c = chunks[int(idx)]
        results.append({
            "score": float(scores[idx]),
            "chunk_id": c["chunk_id"],
            "page": c["page"],
            "text": c["text"]
        })
    return results


def build_prompt(query, results):
    context = "\n\n".join(
        f"[资料{i}] chunk_id={r['chunk_id']} 第{r['page']}页\n{r['text']}"
        for i, r in enumerate(results, start=1)
    )
    return f"""你是一个校园奖学金政策问答助手。
请严格根据下面提供的参考资料回答问题。
如果参考资料中没有答案，请直接说“根据现有资料无法回答”，不要编造。
回答时请标注引用了哪条资料。

参考资料：
{context}

问题：{query}
"""


async def ask_answer(prompt):
    async with semaphore:
        response = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "你是一个严谨的校园政策问答助手。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            timeout=30,
        )
    return response.choices[0].message.content


async def eval_one(q):
    rewritten = await rewrite_query(q["question"])
    results = retrieve_by_vec(rewritten, top_k=5)
    prompt = build_prompt(q["question"], results)
    answer = await ask_answer(prompt)
    return {
        "type": q["type"],
        "question": q["question"],
        "expected": q["expected"],
        "rewritten_query": rewritten,
        "retrieved": [
            {"score": r["score"], "chunk_id": r["chunk_id"], "page": r["page"]}
            for r in results
        ],
        "answer": answer
    }


async def main():
    questions = load_questions(QUESTION_PATH)
    start = time.time()
    records = await asyncio.gather(*[eval_one(q) for q in questions])
    cost = time.time() - start

    out_path = Path(RESULT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for i, r in enumerate(records, start=1):
        print(f"[{i}/{len(records)}] {r['type']} | {r['question']}")
        print("  改写:", r["rewritten_query"])
        print("  回答前80字:", r["answer"][:80].replace("\n", " "))

    print(f"完成，总耗时 {cost:.2f} 秒，结果写入: {RESULT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
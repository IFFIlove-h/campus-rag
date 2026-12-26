import os
import json
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


load_dotenv()

CHUNK_PATH = "parsed/handbook_chunks_300_50.jsonl"
VECTOR_PATH = "parsed/handbook_vectors_300_50.npy"
CHUNKS_ORDER_PATH = "parsed/handbook_chunks_order_300_50.jsonl"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")


def load_chunks(path):
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def retrieve(query, model, vectors, chunks, top_k=3):
    q_vec = model.encode([query], normalize_embeddings=True)[0]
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
    context_lines = []
    for i, r in enumerate(results, start=1):
        context_lines.append(
            f"[资料{i}] chunk_id={r['chunk_id']} 第{r['page']}页\n{r['text']}"
        )
    context = "\n\n".join(context_lines)

    prompt = f"""你是一个校园奖学金政策问答助手。
请严格根据下面提供的参考资料回答问题。
如果参考资料中没有答案，请直接说“根据现有资料无法回答”，不要编造。
回答时请标注引用了哪条资料。

参考资料：
{context}

问题：{query}
"""
    return prompt


def ask_llm(prompt):
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的校园政策问答助手。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    model = SentenceTransformer(MODEL_NAME)
    vectors = np.load(VECTOR_PATH)
    chunks = load_chunks(CHUNKS_ORDER_PATH)

    query = "上一学年有挂科记录还能申请奖学金吗？"
    results = retrieve(query, model, vectors, chunks, top_k=3)

    print("检索 Top3:")
    for r in results:
        print(f"- score={r['score']:.4f} chunk_id={r['chunk_id']} page={r['page']}")

    prompt = build_prompt(query, results)
    print("\nPrompt 长度:", len(prompt))

    answer = ask_llm(prompt)
    print("\n模型回答:")
    print(answer)
import os
import re
import json
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

VECTOR_PATH = "parsed/handbook_vectors_by_article.npy"
CHUNKS_ORDER_PATH = "parsed/handbook_chunks_order_by_article.jsonl"
RESULT_PATH = "eval/results_by_article_llm_rewrite_top5.jsonl"
QUESTION_PATH = "eval/question.txt"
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


def load_questions(path):
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = re.match(r"\[(.*?)\]\s*(.*?)\s*->\s*(.*)", line)
            if not m:
                print("跳过无法解析的行:", line)
                continue
            questions.append({
                "type": m.group(1),
                "question": m.group(2),
                "expected": m.group(3)
            })
    return questions

def rewrite_query(client, query):
    """让 LLM 把口语问题改写成简短检索词，不加泛词。"""
    prompt = f"""你是一个检索查询改写助手。
请把用户问题改写成用于检索《2026年本科生奖学金评定手册》的简短查询。
要求：
1. 保留用户问题里的核心名词（如“基本条件”“公示”“挂科”“补考”等）；
2. 不要添加手册名称；
3. 不要添加“条款”“程序”“标准”“规定”等泛词；
4. 只输出一行查询词，用空格分隔，不要解释。

用户问题：{query}
"""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content.strip()

def retrieve(client, query, model, vectors, chunks, top_k=3):
    query = rewrite_query(client, query)
    print("  改写后:", query)
    q_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q_vec
    top_indices = np.argsort(scores)[::-1][:top_k]
    if "基本条件" in query:
        top10 = np.argsort(scores)[::-1][:10]
        for rank, idx in enumerate(top10, start=1):
            c = chunks[int(idx)]
            print(f"   Q2 Rank {rank}: score={scores[idx]:.4f} chunk_id={c['chunk_id']} page={c['page']}")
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


def ask_llm(client, prompt):
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的校园政策问答助手。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content


def main():
    model = SentenceTransformer(MODEL_NAME)
    vectors = np.load(VECTOR_PATH)
    chunks = load_chunks(CHUNKS_ORDER_PATH)
    questions = load_questions(QUESTION_PATH)
    client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    out_path = Path(RESULT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for i, q in enumerate(questions, start=1):
            print(f"[{i}/{len(questions)}] {q['type']} | {q['question']}")
            results = retrieve(client, q["question"], model, vectors, chunks, top_k=5)
            prompt = build_prompt(q["question"], results)
            answer = ask_llm(client, prompt)

            record = {
                "type": q["type"],
                "question": q["question"],
                "expected": q["expected"],
                "retrieved": [
                    {"score": r["score"], "chunk_id": r["chunk_id"], "page": r["page"]}
                    for r in results
                ],
                "answer": answer
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print("  回答前80字:", answer[:80].replace("\n", " "))

    print("完成，结果写入:", RESULT_PATH)


if __name__ == "__main__":
    main()
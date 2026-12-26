import os
import json
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

load_dotenv()

VECTOR_PATH = "parsed/handbook_vectors_by_article.npy"
CHUNKS_ORDER_PATH = "parsed/handbook_chunks_order_by_article.jsonl"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

app = FastAPI(title="Campus Scholarship RAG API")

embed_model = SentenceTransformer(MODEL_NAME)
vectors = np.load(VECTOR_PATH)
chunks = [
    json.loads(line)
    for line in open(CHUNKS_ORDER_PATH, encoding="utf-8")
    if line.strip()
]
llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


def rewrite_query(query):
    prompt = f"""你是一个检索查询改写助手。
请把用户问题改写成用于检索《2026年本科生奖学金评定手册》的简短查询。
要求：
1. 保留用户问题里的核心名词（如“基本条件”“公示”“挂科”“补考”等）；
2. 不要添加手册名称；
3. 不要添加“条款”“程序”“标准”“规定”等泛词；
4. 只输出一行查询词，用空格分隔，不要解释。

用户问题：{query}
"""
    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content.strip()


def retrieve(query, top_k=5):
    rewritten = rewrite_query(query)
    q_vec = embed_model.encode([rewritten], normalize_embeddings=True)[0]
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
    return rewritten, results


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


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(chunks)}


@app.post("/ask")
def ask(req: AskRequest):
    rewritten, results = retrieve(req.question, top_k=req.top_k)
    prompt = build_prompt(req.question, results)
    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "你是一个严谨的校园政策问答助手。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    answer = response.choices[0].message.content

    return {
        "question": req.question,
        "rewritten_query": rewritten,
        "answer": answer,
        "sources": [
            {
                "chunk_id": r["chunk_id"],
                "page": r["page"],
                "score": r["score"]
            }
            for r in results
        ]
    }
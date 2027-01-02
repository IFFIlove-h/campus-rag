import os
import json
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from pydantic import Field


load_dotenv()

VECTOR_PATH = "parsed/handbook_vectors_by_article.npy"
CHUNKS_ORDER_PATH = "parsed/handbook_chunks_order_by_article.jsonl"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")


class SimpleVectorRetriever(BaseRetriever):
    model: object = Field(default=None)
    vectors: object = Field(default=None)
    chunks: list = Field(default_factory=list)
    top_k: int = 5

    def _get_relevant_documents(self, query: str):
        q_vec = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.vectors @ q_vec
        top_indices = np.argsort(scores)[::-1][:self.top_k]
        docs = []
        for idx in top_indices:
            c = self.chunks[int(idx)]
            docs.append(Document(
                page_content=c["text"],
                metadata={
                    "chunk_id": c["chunk_id"],
                    "page": c["page"],
                    "score": float(scores[idx])
                }
            ))
        return docs


def rewrite_query(query: str) -> str:
    prompt = f"""你是一个检索查询改写助手。
请把用户问题改写成用于检索《2026年本科生奖学金评定手册》的简短查询。
要求：
1. 保留用户问题里的核心名词；
2. 不要添加手册名称；
3. 不要添加“条款”“程序”“标准”“规定”等泛词；
4. 只输出一行查询词，用空格分隔，不要解释。

用户问题：{query}
"""
    llm = ChatOpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        temperature=0,
    )
    return llm.invoke(prompt).content.strip()


def main():
    embed_model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    vectors = np.load(VECTOR_PATH)
    chunks = [
        json.loads(line)
        for line in open(CHUNKS_ORDER_PATH, encoding="utf-8")
        if line.strip()
    ]

    retriever = SimpleVectorRetriever(
        model=embed_model,
        vectors=vectors,
        chunks=chunks,
        top_k=5
    )

    query = "申请奖学金的基本条件有哪些？"
    rewritten = rewrite_query(query)
    print("改写后 query:", rewritten)

    docs = retriever.invoke(rewritten)

    print("Top5 检索结果：")
    for i, d in enumerate(docs, start=1):
        print(i, d.metadata["chunk_id"], d.metadata["page"], round(d.metadata["score"], 4))
        print(d.page_content[:80].replace("\n", " "))
        print("-" * 40)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一个严谨的校园政策问答助手。"),
        ("user", "根据资料回答问题。\n资料：\n{context}\n\n问题：{question}")
    ])

    llm = ChatOpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        temperature=0.2,
    )

    chain = prompt | llm | StrOutputParser()

    context = "\n\n".join(
        f"[资料{i}] chunk_id={d.metadata['chunk_id']} 第{d.metadata['page']}页\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )

    answer = chain.invoke({"question": query, "context": context})
    print("模型回答：")
    print(answer)


if __name__ == "__main__":
    main()
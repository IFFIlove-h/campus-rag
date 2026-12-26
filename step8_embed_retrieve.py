import json
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer


CHUNK_PATH = "parsed/handbook_chunks_by_article.jsonl"
VECTOR_PATH = "parsed/handbook_vectors_by_article.npy"
CHUNKS_ORDER_PATH = "parsed/handbook_chunks_order_by_article.jsonl"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def load_chunks(path):
    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def build_embeddings(chunks, model):
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True)
    return vectors


def save_vectors(vectors, chunks, vector_path, chunks_path):
    Path(vector_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(vector_path, vectors)
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_index(vector_path, chunks_path):
    vectors = np.load(vector_path)
    chunks = load_chunks(chunks_path)
    return vectors, chunks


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


if __name__ == "__main__":
    print("加载模型:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    if Path(VECTOR_PATH).exists() and Path(CHUNKS_ORDER_PATH).exists():
        print("向量文件已存在，直接加载")
        vectors, chunks = load_index(VECTOR_PATH, CHUNKS_ORDER_PATH)
    else:
        chunks = load_chunks(CHUNK_PATH)
        print("chunk 数:", len(chunks))
        vectors = build_embeddings(chunks, model)
        save_vectors(vectors, chunks, VECTOR_PATH, CHUNKS_ORDER_PATH)
        print("向量已保存:", VECTOR_PATH, vectors.shape)

    query = "上一学年有挂科记录还能申请奖学金吗？"
    results = retrieve(query, model, vectors, chunks, top_k=3)

    print("=" * 60)
    print("问题:", query)
    for i, r in enumerate(results, start=1):
        print(f"\nTop {i} | score={r['score']:.4f} | chunk_id={r['chunk_id']} | page={r['page']}")
        print(r["text"][:200])
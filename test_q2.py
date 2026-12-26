import json
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
VECTOR_PATH = "parsed/handbook_vectors_by_article.npy"
CHUNKS_PATH = "parsed/handbook_chunks_order_by_article.jsonl"

model = SentenceTransformer(MODEL_NAME)
vectors = np.load(VECTOR_PATH)
chunks = [json.loads(line) for line in open(CHUNKS_PATH, encoding="utf-8") if line.strip()]

query = "申请奖学金的基本条件有哪些？"
q_vec = model.encode([query], normalize_embeddings=True)[0]
scores = vectors @ q_vec
top_indices = np.argsort(scores)[::-1][:10]

for rank, idx in enumerate(top_indices, start=1):
    c = chunks[int(idx)]
    print(f"Rank {rank} | score={scores[idx]:.4f} | chunk_id={c['chunk_id']} | page={c['page']}")
    print(c["text"][:80].replace("\n", " "))
    print("-" * 40)
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_app.config import RERANK_THRESHOLD, RRF_K, VECTOR_THRESHOLD
from rag_app.rerank import rerank
from rag_app.store import MilvusStore


# ================= 积木 1：TF-IDF 词面索引与检索 =================
def _build_tfidf(chunks: list[dict]):
    if not chunks:
        return None, None
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def tfidf_search(
    query: str,
    chunks: list[dict],
    vectorizer: TfidfVectorizer | None,
    matrix,
    top_k: int = 10,
) -> list[dict]:
    if not chunks or vectorizer is None or matrix is None:
        return []
    q_vec = vectorizer.transform([query])
    scores = (matrix @ q_vec.T).toarray().ravel()
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        results.append({**chunks[idx], "score": float(scores[idx])})
    return results


# ================= 积木 2：RRF 多路倒数排名融合 =================
def rrf_fuse(
    ranked_lists: list[list[dict]],
    k: int = RRF_K,
    top_k: int = 10,
) -> list[dict]:
    scores: dict[tuple[str, int], float] = {}
    doc_map: dict[tuple[str, int], dict] = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs, start=1):
            key = (doc["source"], int(doc["chunk_idx"]))
            if key not in doc_map:
                doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

    sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [{**doc_map[key], "rrf_score": scores[key]} for key in sorted_keys[:top_k]]


# ================= 积木 3 & 4：混合检索器 + 精排 + 拒答门禁 =================
class HybridRetriever:
    def __init__(self, store: MilvusStore | None = None):
        self.store = store or MilvusStore()
        self._chunks: list[dict] = []
        self._vectorizer = None
        self._matrix = None
        self.refresh_index()

    def refresh_index(self) -> None:
        self._chunks = self.store.get_all_chunks()
        self._vectorizer, self._matrix = _build_tfidf(self._chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        recall_k: int = 10,
        mode: str = "hybrid_rerank",  # "vector" | "hybrid" | "hybrid_rerank"
        use_cross_encoder: bool = True,
    ) -> dict:
        if not query or not query.strip():
            return {"hit": False, "docs": [], "reason": "空查询", "top_score": 0.0}

        # 1. Milvus 向量路
        vec_docs = self.store.search(query, top_k=recall_k)

        # 模式 1：纯向量基线（卡 0.55）
        if mode == "vector":
            docs = vec_docs[:top_k]
            top_score = float(docs[0]["score"]) if docs else 0.0
            if not docs or top_score < VECTOR_THRESHOLD:
                return {"hit": False, "docs": [], "reason": "纯向量低于阈值", "top_score": top_score}
            return {"hit": True, "docs": docs, "reason": "ok", "top_score": top_score}

        # 2. TF-IDF 词面路 + RRF 融合去重
        kw_docs = tfidf_search(query, self._chunks, self._vectorizer, self._matrix, top_k=recall_k)
        fused_docs = rrf_fuse([vec_docs, kw_docs], k=RRF_K, top_k=recall_k)

        # 模式 2：混合 RRF 不精排（Day 2 对比实验用）
        if mode == "hybrid":
            docs = fused_docs[:top_k]
            if not docs:
                return {"hit": False, "docs": [], "reason": "未召回任何片段", "top_score": 0.0}
            return {"hit": True, "docs": docs, "reason": "ok", "top_score": float(docs[0]["rrf_score"])}

        # 模式 3（默认主力）：混合 RRF + Cross-Encoder 精排（卡 0.0）
        docs = rerank(query, fused_docs, top_k=top_k, use_cross_encoder=use_cross_encoder)
        top_score = float(docs[0]["rerank_score"]) if docs else 0.0
        threshold = RERANK_THRESHOLD if use_cross_encoder else 0.3
        if not docs or top_score < threshold:
            return {"hit": False, "docs": [], "reason": "精排分低于阈值", "top_score": top_score}
        return {"hit": True, "docs": docs, "reason": "ok", "top_score": top_score}


if __name__ == "__main__":
    retriever = HybridRetriever()
    print(f"已加载全库片段数：{len(retriever._chunks)}")

    for q in ["个人助理 Agent 用了什么技术栈？", "红烧肉怎么做才好吃？"]:
        res = retriever.retrieve(q, top_k=3, mode="hybrid_rerank")
        print(f"\n=== 问题：{q} ===")
        print(f"hit={res['hit']} | top_score={res['top_score']:.4f} | reason={res['reason']}")
        for i, d in enumerate(res["docs"], start=1):
            print(f"  [{i}] ({d['rerank_score']:.4f}) {d['source']}#{d['chunk_idx']}: {d['text'][:60]}...")
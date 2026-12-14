import time
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rag_app.config import RERANK_MODEL_NAME

_reranker:TextCrossEncoder |None = None

def get_reranker()->TextCrossEncoder:
    global _reranker
    if _reranker is None:
        start = time.perf_counter()
        _reranker =TextCrossEncoder(model_name=RERANK_MODEL_NAME)
        print(f"[reranker] loaded model {RERANK_MODEL_NAME} in {time.perf_counter() - start:.2f}s")
    return _reranker

def rerank_simple(query:str,docs:list[dict],top_k:int=3)->list[dict]:
    q_chars =set(query.replace(" ", ""))
    scored=[]
    for d in docs:
        hit = sum(1 for ch in q_chars if ch in d["text"])
        score = hit/len(q_chars) if q_chars else 0.0
        scored.append({**d,"rerank_score":score})
    scored.sort(key=lambda x:x["rerank_score"],reverse=True)
    return scored[:top_k]

def rerank(query:str,docs:list[dict],top_k:int = 3,use_cross_encoder:bool=True)->list[dict]:
    if not docs:
        return []
    if not use_cross_encoder:
        return rerank_simple(query, docs, top_k=top_k)
    try:
        model=get_reranker()
        texts = [d["text"] for d in docs]
        scores=list(model.rerank(query,texts))
        scored = [{**d, "rerank_score": float(s)} for d, s in zip(docs, scores)]
        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]
    except Exception as e:
        print(f"[Reranker] Cross-Encoder 失败，自动降级到 rerank_simple：{e}")
        return rerank_simple(query, docs, top_k=top_k)

if __name__ == "__main__":
    test_docs = [
        {"score": 0.62, "source": "a.md", "text": "今天北京天气晴朗，适合出门散步。"},
        {"score": 0.65, "source": "b.md", "text": "我以前听说过怎么防止大模型瞎编这件事。"},
        {"score": 0.61, "source": "c.md", "text": "RAG 通过检索外部知识库并要求引用出处，能大幅缓解大模型幻觉。"},
    ]
    q = "怎么防止大模型瞎编？"

    print("=== 备胎 rerank_simple（只看字面重合）===")
    for d in rerank(q, test_docs, top_k=3, use_cross_encoder=False):
        print(f"{d['rerank_score']:.4f} | {d['source']} | {d['text']}")

    print("\n=== 主力 Cross-Encoder（真 AI 语义精排）===")
    for d in rerank(q, test_docs, top_k=3, use_cross_encoder=True):
        print(f"{d['rerank_score']:.4f} | {d['source']} | {d['text']}")
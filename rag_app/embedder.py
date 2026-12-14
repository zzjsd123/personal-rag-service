import time
import numpy as np
from fastembed import TextEmbedding
from rag_app.config import EMBED_MODEL_NAME

_model:TextEmbedding |None = None

def get_embedder()->TextEmbedding:
    global _model
    if _model is None:
        t0 = time.perf_counter()
        _model = TextEmbedding(model_name=EMBED_MODEL_NAME)
        print(f"[Embedder]模型加载完成，耗时{time.perf_counter()-t0:.2f}s")
    return _model

def embed_texts(texts:list[str])->list[list[float]]:
    if not texts:
        return []
    model = get_embedder()
    matrix = np.array(list(model.embed(texts)),dtype="float32")
    norms = np.linalg.norm(matrix,axis=1,keepdims=True)
    matrix = matrix/np.where(norms==0,1,norms)
    return matrix.tolist()

def embed_query(text:str)->list[float]:
    return embed_texts([text])[0]

if __name__=="__main__":
    t0 = time.perf_counter()
    v1 = embed_query("RAG 解决了什么问题？")
    print(f"第 1 次：维度={len(v1)}，模长={np.linalg.norm(v1):.4f}，耗时={time.perf_counter() - t0:.3f}s")

    t1 = time.perf_counter()
    v2 = embed_query("什么是 Milvus？")
    print(f"第 2 次：维度={len(v2)}，模长={np.linalg.norm(v2):.4f}，耗时={time.perf_counter() - t1:.3f}s")




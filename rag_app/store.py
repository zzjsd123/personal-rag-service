import json
from collections import Counter
from pymilvus import DataType,MilvusClient
from rag_app.config import COLLECTION_NAME,EMBED_DIM,MILVUS_TOKEN,MILVUS_URI
from rag_app.embedder import embed_query,embed_texts

class MilvusStore:
    def __init__(self,collection_name:str = COLLECTION_NAME):
        self.client = MilvusClient(uri=MILVUS_URI,token=MILVUS_TOKEN)
        self.collection_name = collection_name
        self._ensure_collection()

    def _ensure_collection(self)->None:
        if self.client.has_collection(self.collection_name):
            self.client.load_collection(self.collection_name)
            return
        schema = MilvusClient.create_schema(auto_id=True,enable_dynamic_field=False)
        schema.add_field(field_name="id",datatype=DataType.INT64,is_primary=True,auto_id=True)
        schema.add_field(field_name="vector",datatype=DataType.FLOAT_VECTOR,dim=EMBED_DIM)
        schema.add_field(field_name="source",datatype=DataType.VARCHAR,max_length=512)
        schema.add_field(field_name="chunk_idx",datatype=DataType.INT64)
        schema.add_field(field_name="text",datatype=DataType.VARCHAR,max_length=4096)
        index_params=self.client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="AUTOINDEX",
            metric_type="COSINE",
        )
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params,
            consistency_level="Strong",
        )
        self.client.load_collection(self.collection_name)
    def delete_document(self,source:str)->None:
         expr = f"source=={json.dumps(source,ensure_ascii=False)}"
         self.client.delete(collection_name=self.collection_name,filter=expr)

    def upsert_document(self,source:str,chunks:list[str])->int:
          self.delete_document(source)
          if not chunks:
               return 0
          vectors = embed_texts(chunks)
          rows = [{"vector": vec, "source": source, "chunk_idx": idx, "text": text}
                  for idx, (vec, text) in enumerate(zip(vectors, chunks))
                  ]
          self.client.insert(collection_name=self.collection_name, data=rows)
          return len(rows)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        q_vec = embed_query(query)
        res = self.client.search(
            collection_name=self.collection_name,
            data=[q_vec],
            limit=top_k,
            output_fields=["source", "chunk_idx", "text"],
            consistency_level="Strong",
        )
        return[
        {"score": float(hit["distance"]), "source": hit["entity"]["source"],
         "chunk_idx": hit["entity"]["chunk_idx"], "text": hit["entity"]["text"]}
        for hit in res[0]
        ]
    def list_docs(self) -> dict[str, int]:
        rows = self.client.query(
            collection_name=self.collection_name,
            filter="",
            output_fields=["source"],
            limit=16384,
            consistency_level="Strong",
        )
        return dict(Counter(r["source"] for r in rows))
    def get_all_chunks(self) -> list[dict]:
        rows = self.client.query(
            collection_name=self.collection_name,
            filter="",
            output_fields=["source", "chunk_idx", "text"],
            limit=16384,
            consistency_level="Strong",
        )
        return [
            {"source": r["source"], "chunk_idx": r["chunk_idx"], "text": r["text"]}
            for r in rows
        ]

if __name__ == "__main__":
    store = MilvusStore()
    chunks = [
        "RAG 通过检索外部知识库缓解大模型幻觉。",
        "Milvus 是专为海量向量检索设计的云原生数据库。",
    ]
    store.upsert_document("demo.md", chunks)
    store.upsert_document("demo.md", chunks)  # 故意重复写入验幂等
    print("重复写入后统计（应为 2）：", store.list_docs())
    print("检索结果：", store.search("什么是向量数据库？", top_k=2))
    store.delete_document("demo.md")
    print("删除后统计（应为 {}）：", store.list_docs())
# if __name__=="__main__":
#     store = MilvusStore()
#     print("当前集合：",store.client.list_collections())
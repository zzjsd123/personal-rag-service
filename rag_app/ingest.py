from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rag_app.config import CHUNK_SIZE,CHUNK_OVERLAP,SEPARATORS
from rag_app.store import MilvusStore

SUPPORTED_EXTS ={".md",".txt",".pdf"}
def load_text(file_path:Path)->str:
    suffix = file_path.suffix.lower()
    if suffix in {".md",".txt"}:
        return file_path.read_text(encoding="utf-8")
    if suffix==".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    raise ValueError(f"不支持的文件类型：{suffix}")

def split_text(text:str)->list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators = SEPARATORS,
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]

def ingest_file(file_path: str | Path, store: MilvusStore | None = None) -> int:
    path = Path(file_path)
    store = store or MilvusStore()
    text = load_text(path)
    chunks = split_text(text)
    return store.upsert_document(path.name, chunks)


def ingest_dir(dir_path: str | Path, store: MilvusStore | None = None) -> dict[str, int]:
    store = store or MilvusStore()
    for p in Path(dir_path).iterdir():
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            n = ingest_file(p, store=store)
            print(f"[Ingest] {p.name} -> {n} chunks")
    return store.list_docs()

if __name__=="__main__":
    store = MilvusStore()
    # ingest_dir(Path("../docs"), store=store)
    # print("第一次 list_docs():", store.list_docs())
    #
    # ingest_dir(Path("../docs"), store=store)
    # print("第二次 list_docs():", store.list_docs())
    store = MilvusStore()
    print("重启后直接查云端：", store.list_docs())
    print("搜我的项目经历：", store.search("个人助理 Agent 用了什么技术栈？", top_k=2))
import time
from openai import OpenAI
from rag_app.config import LLM_MODEL_NAME, MAX_HISTORY_TURNS, MOONSHOT_API_KEY, MOONSHOT_BASE_URL

_client:OpenAI | None = None

def get_llm_client() ->OpenAI:
    global  _client
    if _client is None:
        _client = OpenAI(api_key=MOONSHOT_API_KEY, base_url=MOONSHOT_BASE_URL)
    return _client

SYSTEM_PROMPT ="""你是一个严谨地知识库问答助手。请严格遵循一下规则：
1.只能依靠下方【参考资料】回答问题，严禁使用资料之外的外部知识或自行编造。
2.回答中的每个关键事实或结论后面，必须用 [1]、[2] 等形式标注对应的资料编号。
3.如果【参考资料】不足以回答用户问题，请直接回答“根据当前知识库，未找到相关依据。”，不要猜测。
"""

def format_context(docs:list[dict]) ->tuple[str,list[dict]]:
    lines=[]
    # 专门用来收集每条文档的结构化溯源信息
    citations=[]
    for idx , d in enumerate(docs,start=1):
        lines.append(f"[{idx}]来源：{d['source']}(第{d['chunk_idx']}块)\n{d['text']}")
        citations.append({
            "index": idx,
            "source": d["source"],
            "chunk_idx": d["chunk_idx"],
            "text": d["text"],
            "score": d.get("rerank_score", d.get("score", 0.0)),

        })
    return "\n\n".join(lines),citations

_SESSIONS :dict[str,list[dict]]={}
def get_history(session_id:str)->list[dict]:
    history =_SESSIONS.get(session_id,[])
    return history[-(MAX_HISTORY_TURNS * 2):]

def append_history(session_id:str,user_msg:str,assistant_msg:str)->None:
    _SESSIONS.setdefault(session_id,[]).extend([
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ])
def rewrite_query(query:str,history:list[dict])->str:
    if not history:
        return query
    history_text="\n".join(f"{m['role']}:{m['content']}" for m in history)
    prompt=(
        "请根据下方对话历史，把用户的最新问题改写成一个独立、完整、可直接用于检索的问题。\n"
        "要求：补全代词（如“它、这个、上面那个”）指代的对象；不要回答问题，只输出改写后的问题本身。\n\n"
        f"【对话历史】\n{history_text}\n\n"
        f"【最新问题】\n{query}"
    )
    try:
        resp = get_llm_client().chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role":"user","content":prompt}],
        )
        rewritten = (resp.choices[0].message.content or "").strip()
        return rewritten or query
    except Exception as e:
        print(f"[Rewrite] 改写失败，降级使用原问题：{e}")
        return query


REFUSAL_TEXT = "根据当前知识库，未找到相关依据"
def _build_messages(query:str, context_str:str, history:list[dict])->list[dict]:
    messages = [{"role":"system","content":SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({
         "role": "user",
        "content": f"【参考资料】\n{context_str}\n\n【用户问题】\n{query}",
    })
    return messages
def ask(query:str,retriever,session_id:str="default") ->dict:
    history=get_history(session_id)
    standalone_query=rewrite_query(query,history)

    ret = retriever.retrieve(standalone_query,top_k=3,recall_k=10,mode="hybrid_rerank")

    if not ret["hit"]:
        append_history(session_id,query,REFUSAL_TEXT)
        return {
            "answer": REFUSAL_TEXT,
            "citations": [],
            "rewritten_query": standalone_query,
            "hit": False,
        }
    context_str,citations = format_context(ret["docs"])
    messages = _build_messages(query,context_str,history)
    resp = get_llm_client().chat.completions.create(
        model=LLM_MODEL_NAME,
        messages=messages,
    )
    answer = (resp.choices[0].message.content or "").strip()

    # 5. 写入会话历史并返回完整结构
    append_history(session_id, query, answer)
    return {
        "answer": answer,
        "citations": citations,
        "rewritten_query": standalone_query,
        "hit": True,
    }

def call_with_rerty(fn,max_retries:int =3,base_delay:float=1.0):
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as e:
            err_msg=str(e)
            is_rate_limit="429" in err_msg or "RateLimit" in type(e).__name__
            if is_rate_limit and attempt<max_retries -1:
                wait = base_delay*(2**attempt)
                print(f"[LLM] 触发 429 限流，{wait:.1f}s 后第 {attempt + 2} 次重试...")
                time.sleep(wait)
                continue
            raise

def ask_stream(query:str,retriever,session_id:str="default"):
    history=get_history(session_id)
    standalone_query=rewrite_query(query,history)
    ret=retriever.retrieve(standalone_query,top_k=3,recall_k=10,mode="hybrid_rerank")

    if not ret["hit"]:
        append_history(session_id,query,REFUSAL_TEXT)
        yield{"type":"meta","citations":[],"rewritten_query":standalone_query,"hit":False}
        yield{"type":"token","content":REFUSAL_TEXT}
        yield{"type":"done"}
        return
    context_str,citations = format_context(ret["docs"])
    yield {"type":"meta","citations":citations,"rewritten_query":standalone_query,"hit":True}

    messages=_build_messages(query,context_str,history)
    stream=call_with_rerty(
        lambda :get_llm_client().chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=messages,
            stream=True,
        )
    )

    chunks=[]
    for chunk in stream:
        delta=chunk.choices[0].delta.content
        if delta:
            chunks.append(delta)
            yield{"type": "token", "content": delta}

    full_answer="".join(chunks).strip()
    append_history(session_id,query,full_answer)
    yield{"type": "done"}

if __name__ == "__main__":
    from rag_app.retriever import HybridRetriever

    retriever = HybridRetriever()
    sid = "test_u1"

    # 测试 1：第 1 轮正常提问（验引用 [1][2]）
    print("\n=== 测试 1：第 1 轮提问 ===")
    r1 = ask("个人助理 Agent 用了什么技术栈？", retriever, session_id=sid)
    print("改写后：", r1["rewritten_query"])
    print("回答：", r1["answer"])
    print("引用条数：", len(r1["citations"]))

    time.sleep(2)

    # 测试 2：第 2 轮故意用“它”追问（验多轮记忆 + Query Rewrite）
    print("\n=== 测试 2：第 2 轮代词追问 ===")
    r2 = ask("它怎么解决大模型限流和幻觉问题的？", retriever, session_id=sid)
    print("改写后（应补全‘个人助理 Agent’）：", r2["rewritten_query"])
    print("回答：", r2["answer"])

    # 测试 3：库外无答案题（验拒答短路，不花钱秒返回）
    print("\n=== 测试 3：库外拒答 ===")
    r3 = ask("红烧肉怎么做才好吃？", retriever, session_id=sid)
    print("hit =", r3["hit"], "| 回答 =", r3["answer"])

    time.sleep(2)

    # 测试 4：流式打字机输出（为 Day 4 SSE 铺路）
    print("\n=== 测试 4：流式输出 ask_stream ===")
    for event in ask_stream("王位的院校和毕业时间是什么？", retriever, session_id="test_stream"):
        if event["type"] == "meta":
            print(f"[meta] hit={event['hit']} | 引用={len(event['citations'])}条")
            print("回答：", end="", flush=True)
        elif event["type"] == "token":
            print(event["content"], end="", flush=True)
        elif event["type"] == "done":
            print("\n[done] 流式结束！")
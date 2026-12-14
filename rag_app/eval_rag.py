import re
import time

from rag_app.generator import ask_stream
from rag_app.retriever import HybridRetriever

# 10 道检索层评测题（7 道库内简历题 + 3 道库外拒答题）
RETRIEVAL_CASES = [
    {"q": "个人助理 Agent 用了什么技术栈？",       "should_hit": True,  "keywords": ["LangChain", "OpenAI", "kimi-k2.6"]},
    {"q": "RAG 项目用了什么向量库和切分器？",     "should_hit": True,  "keywords": ["FAISS", "Milvus", "RecursiveCharacterTextSplitter"]},
    {"q": "什么时候可以到岗实习，能实习多久？",   "should_hit": True,  "keywords": ["2027", "4–6", "4-6"]},
    {"q": "熟悉哪些 Agent 协议和架构模式？",      "should_hit": True,  "keywords": ["ReAct", "MCP", "A2A"]},
    {"q": "怎么防止大模型瞎编或用假模型测试？",   "should_hit": True,  "keywords": ["pytest", "RAG", "幻觉", "假模型"]},
    {"q": "本科就读于哪所学校、什么专业？",       "should_hit": True,  "keywords": ["河南师范大学", "计算机"]},
    {"q": "项目里用什么做向量化模型？",           "should_hit": True,  "keywords": ["bge-small-zh-v1.5", "fastembed"]},
    # 3 道库外无答案题（检验门禁是否能拦截）
    {"q": "红烧肉怎么做才好吃？",                 "should_hit": False, "keywords": []},
    {"q": "Kubernetes 的 Ingress 怎么配置？",     "should_hit": False, "keywords": []},
    {"q": "明天北京天气怎么样？",                 "should_hit": False, "keywords": []},
]


def _match_keywords(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(kw.lower() in low for kw in keywords)


def eval_retrieval_mode(retriever: HybridRetriever, mode: str) -> dict:
    top1_ok = 0
    top3_ok = 0
    refusal_total = 0
    refusal_ok = 0
    latencies = []

    for case in RETRIEVAL_CASES:
        t0 = time.perf_counter()
        res = retriever.retrieve(case["q"], top_k=3, recall_k=10, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)

        if not case["should_hit"]:
            refusal_total += 1
            if res["hit"] is False:
                refusal_ok += 1
                top1_ok += 1
                top3_ok += 1
        else:
            if res["hit"] and res["docs"]:
                if _match_keywords(res["docs"][0]["text"], case["keywords"]):
                    top1_ok += 1
                merged = "\n".join(d["text"] for d in res["docs"])
                if _match_keywords(merged, case["keywords"]):
                    top3_ok += 1

    n = len(RETRIEVAL_CASES)
    return {
        "mode": mode,
        "top1": top1_ok / n * 100,
        "top3": top3_ok / n * 100,
        "refusal": refusal_ok / refusal_total * 100 if refusal_total else 0.0,
        "avg_ms": sum(latencies) / n,
    }


def eval_end_to_end(retriever: HybridRetriever) -> None:
    print("\n================ 端到端生成层抽检（TTFT & 引用遵循率） ================")
    e2e_cases = [
        {"q": "个人助理 Agent 用了什么技术栈？", "should_hit": True,  "sid": "e2e_u1"},
        {"q": "它用了哪些模型和框架？",           "should_hit": True,  "sid": "e2e_u1"},  # 同 sid 验多轮改写
        {"q": "红烧肉怎么做才好吃？",             "should_hit": False, "sid": "e2e_u2"},
    ]
    for c in e2e_cases:
        t0 = time.perf_counter()
        ttft_ms = None
        chunks = []
        hit = False
        rewritten = ""

        for ev in ask_stream(c["q"], retriever, session_id=c["sid"]):
            if ev["type"] == "meta":
                hit = ev["hit"]
                rewritten = ev.get("rewritten_query", "")
            elif ev["type"] == "token":
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000
                chunks.append(ev["content"])

        total_ms = (time.perf_counter() - t0) * 1000
        answer = "".join(chunks)
        has_citation = bool(re.search(r"\[\d+\]", answer))
        print(
            f"问题={c['q']} | 改写={rewritten} | hit={hit} | "
            f"含[1]引用={has_citation} | TTFT={ttft_ms or 0:.0f}ms | 总耗时={total_ms:.0f}ms"
        )
        time.sleep(2)


if __name__ == "__main__":
    retriever = HybridRetriever()
    # 预热一次，排除冷启动加载时间
    retriever.retrieve("预热", mode="hybrid_rerank")

    print("\n================ 检索层三方案量化对比（10 题） ================")
    print(f"{'模式':<16} | {'Top-1 准确率':>12} | {'Top-3 准确率':>12} | {'拒答准确率':>10} | {'平均耗时(ms)':>12}")
    print("-" * 76)
    for m in ["vector", "hybrid", "hybrid_rerank"]:
        s = eval_retrieval_mode(retriever, m)
        print(
            f"{s['mode']:<16} | {s['top1']:>11.1f}% | {s['top3']:>11.1f}% | "
            f"{s['refusal']:>9.1f}% | {s['avg_ms']:>11.1f}"
        )

    eval_end_to_end(retriever)
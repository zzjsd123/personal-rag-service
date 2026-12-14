import time
from rag_app.retriever import HybridRetriever

# 1. 定义 10 条黄金评测集（示例结构，具体问题按你知识库里的真实内容填）
TEST_CASES = [
    # should_hit=True 表示库里有答案，must_contain 是标准答案必须包含的关键词之一
    {"q": "个人助理 Agent 用了什么技术栈？", "should_hit": True,  "keywords": ["LangChain", "FastAPI", "Python"]},
    {"q": "你的院校和预计毕业时间是什么？",   "should_hit": True,  "keywords": ["河南师范大学", "2028"]},
    # ... 补齐至 7~8 条库内题（覆盖字面精确 + 语义改写）...
    # should_hit=False 表示库外无答案，门禁必须返回 hit=False 才算对！
    {"q": "红烧肉怎么做才好吃？",             "should_hit": False, "keywords": []},
    {"q": "Kubernetes 怎么配置 Ingress？",    "should_hit": False, "keywords": []},
]


def is_hit_correct(res: dict, case: dict) -> bool:
    # 情况 A：这道题本来就该拒答
    if not case["should_hit"]:
        return res["hit"] is False
    # 情况 B：这道题应该命中，但门禁误杀拒答了 → 错
    if not res["hit"]:
        return False
    # 把返回的所有 chunk 拼起来，检查是否包含任意一个标准关键词
    merged_text = "\n".join(d["text"] for d in res["docs"]).lower()
    return any(kw.lower() in merged_text for kw in case["keywords"])


def is_top1_correct(res: dict, case: dict) -> bool:
    if not case["should_hit"]:
        return res["hit"] is False
    if not res["hit"] or not res["docs"]:
        return False
    top1_text = res["docs"][0]["text"].lower()
    return any(kw.lower() in top1_text for kw in case["keywords"])


def evaluate_mode(retriever: HybridRetriever, mode: str) -> dict:
    top1_ok = 0
    top3_ok = 0
    refusal_total = 0
    refusal_ok = 0
    latencies = []

    for case in TEST_CASES:
        t0 = time.perf_counter()
        res = retriever.retrieve(case["q"], top_k=3, recall_k=10, mode=mode)
        latencies.append((time.perf_counter() - t0) * 1000)  # 毫秒 ms

        if is_top1_correct(res, case):
            top1_ok += 1
        if is_hit_correct(res, case):
            top3_ok += 1
        if not case["should_hit"]:
            refusal_total += 1
            if res["hit"] is False:
                refusal_ok += 1

    n = len(TEST_CASES)
    return {
        "mode": mode,
        "top1_acc": top1_ok / n * 100,
        "top3_acc": top3_ok / n * 100,
        "refusal_acc": (refusal_ok / refusal_total * 100) if refusal_total else 0.0,
        "avg_ms": sum(latencies) / n,
    }


if __name__ == "__main__":
    retriever = HybridRetriever()
    # 先预热一次模型，避免把 Cross-Encoder 冷启动加载时间算进第一道题延迟
    retriever.retrieve("预热", mode="hybrid_rerank")

    modes = ["vector", "hybrid", "hybrid_rerank"]
    print(f"{'模式':<16} | {'Top-1 准确率':>12} | {'Top-3 准确率':>12} | {'拒答准确率':>10} | {'平均耗时(ms)':>12}")
    print("-" * 76)
    for m in modes:
        stat = evaluate_mode(retriever, m)
        print(
            f"{stat['mode']:<16} | "
            f"{stat['top1_acc']:>11.1f}% | "
            f"{stat['top3_acc']:>11.1f}% | "
            f"{stat['refusal_acc']:>9.1f}% | "
            f"{stat['avg_ms']:>11.1f}"
        )
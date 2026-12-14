# Personal RAG 知识库问答服务

一个从零工程化落地的**云原生多轮 RAG 知识库问答系统**，集成了云端 Milvus 幂等持久化、TF-IDF + 语义向量双路混合检索、RRF 倒数排名融合、本地 ONNX Cross-Encoder 二阶段精排、双级拒答门禁、多轮 Query 改写、`[1][2]` 引用溯源、FastAPI SSE 流式输出、零依赖单文件 Web 前端与 Docker 容器化部署。

- **在线公网体验（魔搭创空间）**：https://modelscope.cn/studios/asdzxccbjjng/personal-rag-v2

---

## 系统架构

```text
用户提问 (query, session_id)
   │
   ▼
[多轮会话滑动窗口] ── 第 1 轮跳过 / 第 2 轮起 Query Rewrite（指代消解 + 异常降级）
   │
   ├──▶ [语义路] Milvus (Zilliz Cloud) + bge-small-zh-v1.5 (COSINE, Top-10)
   ├──▶ [词面路] TF-IDF (char_wb 2–3元, Top-10)
   │
   ▼
[RRF 倒数排名融合 (k=60)] ── 按 (source, chunk_idx) 去重合并
   │
   ▼
[Cross-Encoder 二阶段精排] ── jinaai/jina-reranker-v2-base-multilingual (异常自动降级)
   │
   ├── hit == False (< 0.0) ──▶ 【代码层短路拒答】0 Token / 0 幻觉 / ~1.03s 响应
   └── hit == True  (>= 0.0) ─▶ [1][2] 编号上下文 + kimi-k2.6 (429 指数退避)
                                      │
                                      ▼
                       FastAPI SSE (/chat/stream) ──▶ 单文件 Web UI 实时打字机 + 引用折叠卡片
```

---

## 核心工程亮点

1. **云端 Milvus 持久化与幂等入库**：显式定义 5 字段 Schema（`id/vector/source/chunk_idx/text`）、`AUTOINDEX + COSINE` 索引与 `Strong` 强一致性；支持 `.md / .txt / .pdf` 递归切分（`chunk_size=200, overlap=30`）与按文件名 **Delete-then-Insert 幂等写入**，重启秒查零冗余。
2. **两阶段检索漏斗与两级阈值门禁**：`bge-small-zh-v1.5` 全局单例加载（冷启 `0.2s`、热查 `4ms`）；RRF（`k=60`）消除语义路与词面路量纲差异；`jina-reranker-v2` 精排后以 logit `0.0` 做终审门禁，有效拦截字面相似但语义无关的陷阱句与库外问题。
3. **多轮追问与引用溯源**：按 `session_id` 维护最近 3 轮滑动窗口历史（仅存干净问答不存大段检索上下文），自动改写代词追问；生成结果强约束 `[1][2]` 引用标号，前端支持一键展开原文出处与分数。
4. **生产级 FastAPI SSE + Docker 分层构建**：`lifespan` 启动一次性预热、全局 HTTP 耗时中间件写 `X-Process-Time-Ms`、文档增删自动触发 `refresh_index()` 同步 TF-IDF 索引、429 指数退避重试；分层缓存 `Dockerfile` 兼容 `PORT` 动态端口与国内镜像加速。

---

## 控制变量量化评测（`eval_rag.py` 实测）

### 1. 检索层三方案对比（10 题：7 道库内题 + 3 道库外拒答题）

| 检索模式 | Top-1 准确率 | Top-3 准确率 | 库外拒答准确率 | 平均检索耗时 |
| :--- | :---: | :---: | :---: | :---: |
| `vector`（纯向量 + 阈值 `0.55`） | 60.0% | 60.0% | 66.7% | 431.1 ms |
| `hybrid`（向量 + TF-IDF + RRF `k=60`） | **70.0%** | **70.0%** | 0.0% | 440.2 ms |
| `hybrid_rerank`（+ Cross-Encoder + 阈值 `0.0`） | 60.0% | 60.0% | **100.0%** | 1239.1 ms |

> **实测结论**：引入 TF-IDF + RRF 仅增 `9ms` 即把召回准确率提升 `+10%`；但 RRF 排名分缺乏绝对相关性含义，无法拒答；叠加 Cross-Encoder 与 `0.0` logit 门禁后，库外拒答准确率由 `66.7%` 提升至 **`100.0%`**。

### 2. 端到端生成层抽检（引用遵循率 & 延迟）

| 测试场景 | 检索词改写（Query Rewrite） | 命中状态 | `[1]` 引用遵循 | 总耗时 |
| :--- | :--- | :---: | :---: | :---: |
| 单轮技术栈问答 | 跳过改写（首轮优化） | `hit=True` | ✅ `True` | 7.23 s |
| 第 2 轮代词追问（“它用了哪些模型和框架？”） | 自动补全为“个人助理 Agent 用了哪些模型和框架？” | `hit=True` | ✅ `True` | 17.40 s |
| 库外无答案题（“红烧肉怎么做才好吃？”） | 跳过改写 | `hit=False`（短路拒答） | — | **1.03 s** |

---

## 快速启动

### 1. 本地运行
```bash
# 1. 配置环境变量（参考 .env.example 填入你的密钥）
cp .env.example .env

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动 FastAPI 服务（访问 http://127.0.0.1:8000/ 与 /docs）
uvicorn rag_app.api:app --host 0.0.0.0 --port 8000
```

### 2. Docker 运行
```bash
docker build -t personal-rag-service .
docker run -p 7860:7860 --env-file .env personal-rag-service
```

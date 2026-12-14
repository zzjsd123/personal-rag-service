# 1. 选用精简版 Python 3.12 镜像（体积约 150MB，远小于完整版 1GB）
FROM python:3.12-slim

# 2. 设定容器内工作目录
WORKDIR /app

# 3. 关键环境变量：禁止生成 .pyc、强制日志实时输出、国内 HuggingFace 镜像加速下载模型
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com

# 4. ★ 先单独拷贝 requirements.txt 并安装依赖（利用 Docker 分层缓存！）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 5. 再拷贝业务代码与静态前端（以后改代码重新构建时，第 4 步直接命中缓存秒过！）
COPY rag_app ./rag_app
COPY static ./static

# 6. 声明端口并启动 uvicorn（必须绑 0.0.0.0，默认兼容魔搭创空间 7860 端口）
EXPOSE 7860
CMD ["sh", "-c", "uvicorn rag_app.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
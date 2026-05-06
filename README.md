# 企业级 AI 知识库 MVP

这是一个简化版 RAG 知识库：

- **大语言模型**：OpenAI API Key
- **Embedding**：Ollama 本地模型
- **后端**：FastAPI
- **RAG 框架**：LangChain
- **向量库**：Chroma，本地持久化
- **元数据**：SQLite

支持文档上传、切片向量化、语义检索、非流式问答、SSE 流式问答和一个简单 Web 页面。

## 支持文档

- PDF
- DOCX
- PPTX
- XLSX / XLS
- CSV / TSV
- Markdown
- HTML
- TXT
- JSON

## 项目结构

```text
app/
  main.py                    # FastAPI API
  core/config.py             # MVP 配置
  models/schemas.py          # API 入参/出参
  services/
    document_loader.py       # 文档解析
    document_service.py      # 上传、解析、切片、入库
    embeddings.py            # Ollama Embedding
    vector_store.py          # Chroma 向量库
    rag_service.py           # OpenAI RAG 问答
    repository.py            # SQLite 元数据
  static/index.html          # 简单 Web UI
data/
  uploads/                   # 上传文件
  chroma/                    # Chroma 向量数据
```

## 你只需要改哪些 `.env`

复制配置文件：

```powershell
copy .env.example .env
```

然后主要修改这一项：

```env
OPENAI_API_KEY=你的OpenAI API Key
```

其他默认即可：

```env
OPENAI_CHAT_MODEL=gpt-4o-mini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

## 启动 Ollama Embedding

先安装并启动 Ollama，然后执行：

```powershell
ollama pull nomic-embed-text
ollama serve
```

如果 Ollama 已经在后台运行，可以不用执行 `ollama serve`。

## 本地启动

```powershell
cd "D:\System-D\Documents\New project"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

编辑 `.env`，填入：

```env
OPENAI_API_KEY=你的OpenAI API Key
```

启动服务：

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

访问：

- Web UI: <http://localhost:8000>
- API 文档: <http://localhost:8000/docs>

## Docker 启动

```powershell
copy .env.example .env
# 编辑 .env，填 OPENAI_API_KEY
docker compose up --build
```

> 注意：如果在 Docker 容器里访问宿主机 Ollama，可能需要把 `OLLAMA_BASE_URL` 改成 `http://host.docker.internal:11434`。

## API 示例

### 上传文档

```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -F "knowledge_base=default" \
  -F "files=@./example.pdf"
```

### 语义检索

```bash
curl -X POST "http://localhost:8000/api/retrieval/search" \
  -H "Content-Type: application/json" \
  -d "{\"knowledge_base\":\"default\",\"query\":\"报销流程是什么？\",\"top_k\":5}"
```

### 问答

```bash
curl -X POST "http://localhost:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d "{\"knowledge_base\":\"default\",\"message\":\"报销流程是什么？\",\"top_k\":5}"
```

### 流式问答

```bash
curl -N -X POST "http://localhost:8000/api/chat/stream" \
  -H "Content-Type: application/json" \
  -d "{\"knowledge_base\":\"default\",\"message\":\"报销流程是什么？\",\"top_k\":5}"
```

## 常用参数

```env
CHUNK_SIZE=900          # 文档切片大小
CHUNK_OVERLAP=150      # 切片重叠
DEFAULT_TOP_K=5        # 默认召回数量
MAX_UPLOAD_MB=100      # 上传大小限制
```

代码里接口最大召回数目前限制为 `30`，位置：

```text
app/models/schemas.py
```

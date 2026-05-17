# 企业级 AI 知识库 (RAG 全链路优化)

基于 LangChain + Chroma + FastAPI 的多模态 RAG 问答系统，覆盖离线索引、在线检索、效果测评与工程优化全链路。

## 技术栈

- **LLM**: OpenAI API (gpt-4o-mini)
- **Embedding**: Ollama 本地模型
- **RAG 框架**: LangChain
- **向量库**: Chroma 本地持久化
- **元数据**: SQLite
- **OCR**: EasyOCR (图片文字提取)
- **VLM**: OpenAI Vision API (图片语义理解)
- **重排**: BGE Reranker (CrossEncoder)
- **测评**: RAGAS + MRR + Hit@K

## 全链路功能

### 离线索引优化
- 支持 PDF / DOCX / PPTX / Excel / CSV / Markdown / HTML / TXT / JSON 等十余种格式
- **OCR + VLM 图文提取**: 对包含图片的文档（PDF/DOCX/PPTX），自动提取图片并进行 OCR 文字识别 + VLM 语义描述
- 基于 `RecursiveCharacterTextSplitter` 适配中文标点的切分策略
- 结合 jieba 分词的 BM25 与 Ollama 稠密向量构建**混合索引**
- **文档 Hash 增量索引**: SHA-256 去重检测，同一文件重复上传自动跳过，增量新增/修改/删除快速同步

### 在线检索优化
- **查询改写**: LLM 驱动的 Query Expansion，扩展检索覆盖面
- **多路召回**: BM25 + 稠密向量双路召回，RRF 融合排序
- **Rerank 精排**: CrossEncoder 对候选结果重排序，提升 top-k 准确率
- **引用核查**: 答案中标注来源序号，支持返回引用的文档块信息
- **低置信度二次检索**: 当召回分数低于阈值时自动触发二次检索，扩展召回结果

### 测评与量化分析
- **RAGAS 测评框架**: faithfulness / answer_relevancy / context_precision / context_recall
- **检索指标**: MRR / Hit@K / Precision@K / Recall@K
- 支持对切分策略、召回参数、重排模型进行量化对比

### 工程架构
- **工厂模式解耦**: 文档解析、切块、向量化、查询改写、Rerank 等链路均注册为可插拔模块，通过配置 (`factory_*`) 动态切换实现
- **分层缓存**: 两级缓存（内存 LRU + 磁盘 pickle），复用 QA 结果及索引结构，支持 TTL 过期与选择性失效
- **增量同步**: 文档新增、修改、删除时自动同步向量库与元数据，并清除相关缓存

## 项目结构

```text
app/
  main.py                    # FastAPI API + 测评端点
  core/config.py             # 全链路配置（含工厂/缓存/OCR/二次检索等）
  models/schemas.py          # API 入参/出参 + 测评 schema
  services/
    document_loader.py       # 文档解析（集成 OCR/VLM）
    document_service.py      # 上传、解析、切片、入库（含 Hash 增量索引）
    document_processor.py    # OCR + VLM 图文提取模块
    embeddings.py            # Ollama Embedding
    vector_store.py          # Chroma 向量库
    hybrid_retriever.py      # BM25 + 稠密混合检索 + Rerank
    rag_service.py           # RAG 问答（含二次检索 + 缓存）
    splitter.py              # 文本切分
    repository.py            # SQLite 元数据（文件 Hash 追踪）
    factory.py               # 工厂模式注册与创建
    cache.py                 # 分层缓存（内存 + 磁盘）
  evaluation/
    metrics.py               # MRR / Hit@K / Precision@K / Recall@K
    runner.py                # RAGAS + 检索/生成联合测评流程
  static/index.html          # Web UI
data/
  uploads/                   # 上传文件
  chroma/                    # Chroma 向量数据
  cache/                     # 磁盘缓存
```

## 快速启动

```powershell
copy .env.example .env
# 编辑 .env，填入 OPENAI_API_KEY
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/documents/upload` | 上传并索引文档（Hash 去重） |
| GET | `/api/documents` | 文档列表 |
| DELETE | `/api/documents/{id}` | 删除文档及向量 |
| POST | `/api/retrieval/search` | 语义检索 |
| POST | `/api/chat` | 非流式 RAG 问答 |
| POST | `/api/chat/stream` | SSE 流式问答 |
| POST | `/api/evaluation/run` | 检索+生成联合测评 |
| POST | `/api/evaluation/retrieval` | 仅检索测评 |
| POST | `/api/evaluation/generation` | 仅生成测评（RAGAS） |

## 关键配置

```env
# 文档处理
CHUNK_SIZE=900
CHUNK_OVERLAP=150

# 混合检索
BM25_TOP_K=15
VECTOR_TOP_K=15
RERANK_TOP_N=3

# 低置信度二次检索
SECONDARY_RETRIEVAL_ENABLED=true
SECONDARY_RETRIEVAL_THRESHOLD=0.35

# OCR / VLM
OCR_ENABLED=true
VLM_ENABLED=true

# 缓存
CACHE_ENABLED=true
CACHE_TTL_SECONDS=3600

# 工厂模式组件选择
FACTORY_PARSER=default
FACTORY_RERANKER=cross_encoder
```

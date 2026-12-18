# 🔍 RAG Pipeline + OpenAI API Personal Assistant

> A from-scratch **Retrieval-Augmented Generation (RAG)** pipeline built with LangChain, Sentence-Transformers and ChromaDB, plugged into multiple LLMs (OpenAI GPT, Groq) — plus a hands-on **OpenAI API** notebook with an AI Personal Assistant.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)
![OpenAI](https://img.shields.io/badge/OpenAI-API-black)

---

## 📌 Overview

LLMs hallucinate and don't know your private data. **RAG** fixes this by retrieving relevant chunks from your own documents and passing them to the LLM as context.

This repo has two notebooks:

| # | Notebook | What it covers |
|---|----------|----------------|
| 1 | `1-RAG_pipeline.ipynb` | Full RAG: ingestion → chunking → embeddings → vector store → retrieval → LLM answer |
| 2 | `openai_api.ipynb` | OpenAI Responses API, vision input, AI Personal Assistant, image generation & editing |

---

## 🧠 RAG Architecture

```
PDFs / TXT ─► Documents ─► Chunks ─► Embeddings ─► ChromaDB
                                                      │
User Query ─► Query Embedding ─► Top-K Similarity Search
                                                      │
                          Context + Query ─► LLM ─► Answer
```

This follows the **Naive RAG** paradigm (Indexing → Retrieval → Generation) described in
[*Retrieval-Augmented Generation for Large Language Models: A Survey*](https://arxiv.org/abs/2312.10997) (Gao et al., 2023), which is included in `data/pdfs/` as sample input.

---

## 🔄 Workflow

1. **Load data** – `TextLoader` for `.txt`, `PyPDFLoader` / `PyMuPDFLoader` for PDFs (a `load_all_pdfs()` helper ingests a whole folder)
2. **Chunk** – `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=50`)
3. **Embed** – `all-MiniLM-L6-v2` via an `EmbeddingManager` class (384-dim vectors)
4. **Store** – persistent `ChromaDB` collection via a `VectorStoreManager` class (ids, embeddings, text, metadata)
5. **Retrieve** – `RAGRetriever` embeds the query, runs top-K search, filters by similarity score threshold
6. **Generate** – retrieved context + query → prompt → LLM (`generate_output()`)

---

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| Orchestration | LangChain |
| Document Loaders | PyPDF, PyMuPDF, TextLoader |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Vector DB | ChromaDB (persistent) |
| LLMs | OpenAI (`gpt-5.4`), Groq (`qwen/qwen3-32b`) |
| Similarity | Cosine similarity (scikit-learn) |

---

## 🤖 LLM Integrations

| Provider | Library | Model | Notes |
|----------|---------|-------|-------|
| OpenAI | `langchain-openai` | `gpt-5.4` | `llm.invoke(prompt)` ✅ |
| Groq | `langchain-groq` | `qwen/qwen3-32b` | Fast, free-tier friendly ✅ |
| Anthropic | `langchain-anthropic` | — | Placeholder for extension |

---

## 🎯 OpenAI API Notebook

- ✅ Text generation with the **Responses API**
- ✅ System + user roles (e.g. "act like a math teacher")
- ✅ **Vision** – question answering over an image URL
- ✅ **AI Personal Assistant** – Q&A and 2–3 sentence **email summarizer**
- ✅ **Image generation** (Responses API tool + Images API, `gpt-image-1.5`)
- ✅ **Image editing** – recolor a generated image with a prompt

---

## 📁 Project Structure

```
RAG-Pipeline-and-AI-Personal-Assistant/
│
├── 1-RAG_pipeline.ipynb
├── openai_api.ipynb
├── data/
│   ├── Python.txt
│   ├── pdfs/
│   │   └── research2.pdf
│   └── vector_store/        # auto-created by ChromaDB (git-ignored)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

```bash
# 1. Clone
git clone https://github.com/ArchitJain-13/RAG-Pipeline-and-AI-Personal-Assistant.git
cd RAG-Pipeline-and-AI-Personal-Assistant

# 2. Create environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install
pip install -r requirements.txt

# 4. Add API keys (never hard-code them)
echo OPENAI_API_KEY=your-key > .env
echo GROQ_API_KEY=your-key >> .env

# 5. Run
jupyter notebook
```

> ⚠️ The notebooks use a `"paste-your-api-key-here"` placeholder. Load keys from environment variables (`os.getenv`) and **never commit real keys**.

---

## 💡 Example

```python
rag_retriever = RAGRetriever(embedding_manager, vector_store)
answer = generate_output("What is RAG?", rag_retriever, llm)
print(answer)
```

---

## 📚 Key Learnings

- Why chunk size/overlap affects retrieval quality (precision vs. context)
- Embedding the query with the **same model** used at indexing time
- Retrieval limitations of Naive RAG, motivating Advanced & Modular RAG (reranking, query rewriting, hybrid search)
- Swapping LLM providers without changing the retrieval layer

---

## 🔮 Future Improvements

- [ ] Reranking (e.g. bge-reranker / Cohere Rerank)
- [ ] Hybrid retrieval (BM25 + dense)
- [ ] Query rewriting / multi-query expansion
- [ ] RAG evaluation with RAGAS (faithfulness, context relevance)
- [ ] Streamlit / FastAPI front end

---

## 👤 Author

**Archit Jain**
🔗 [GitHub](https://github.com/ArchitJain-13) · [LinkedIn](https://linkedin.com/in/architjain1302)

---

⭐ If you found this useful, consider starring the repo!

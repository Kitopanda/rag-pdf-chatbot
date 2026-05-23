# RAG Pipeline – PDF Chunking & Retrieval

A Retrieval-Augmented Generation pipeline that loads PDFs, chunks them,
embeds the chunks with (Azure) OpenAI, stores them in a FAISS vector
database, and retrieves the most relevant chunks for any user query.

## Project Structure
```
rag_project/
├── rag_pipeline.py        # Main pipeline script
├── requirements.txt       # Python dependencies
├── .env.example           # Template for API credentials
├── pdfs/                  # Place your 2-3 PDF files here
└── faiss_index/           # FAISS vectorstore (auto-created)
```

## Setup

1. **Create a virtual environment**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Then edit `.env` and add your Azure OpenAI key, endpoint, and
   deployment names.

4. **Add your PDFs**
   Drop 2-3 PDF files (manuals, reports, etc.) into the `pdfs/`
   folder.

## Run

```bash
python rag_pipeline.py
```

You'll see:
- The total number of chunks created
- The average chunk size
- The top-K most relevant chunks for a sample query
- A GPT-generated answer using those chunks (if Azure OpenAI is set up)
- An interactive prompt for your own queries

## How It Works (Pipeline Steps)

1. **Load** – `PyPDFLoader` reads each PDF page by page.
2. **Chunk** – `RecursiveCharacterTextSplitter` breaks the text into
   ~1000-character chunks with 200-character overlap.
3. **Embed** – `AzureOpenAIEmbeddings` turns each chunk into a vector.
4. **Store** – Vectors go into a `FAISS` index (saved to disk).
5. **Retrieve** – `similarity_search` finds the chunks closest to a
   query vector.
6. **Generate** – `RetrievalQA` feeds those chunks to GPT to produce a
   grounded answer.

## Switching from Azure OpenAI to Standard OpenAI

Replace the imports and class names in `rag_pipeline.py`:
```python
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```
and set `OPENAI_API_KEY` in `.env`.

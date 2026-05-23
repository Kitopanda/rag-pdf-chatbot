# Project Report: RAG Pipeline with PDF Chunking and Retrieval

## 1. Introduction
Retrieval-Augmented Generation (RAG) bridges the gap between static
large language models and dynamic, document-grounded knowledge. Instead
of relying purely on the LLM's pre-trained memory, a RAG pipeline
retrieves relevant passages from a user's own documents at query time
and feeds them to the model. This makes answers more accurate, more
current, and verifiable.

The objective of this project is to build a working RAG pipeline that:
- Loads and chunks multiple PDF documents
- Generates embeddings for each chunk
- Stores those embeddings in a FAISS vector database
- Retrieves the most relevant chunks for any user question

## 2. Implementation Overview

**Tools used**
- Python 3.10+
- LangChain (document loaders, text splitter, retrieval chain)
- PyPDFLoader for PDF parsing
- RecursiveCharacterTextSplitter for chunking
- Azure OpenAI for embeddings (`text-embedding-ada-002`) and chat
  (`gpt-4o-mini`)
- FAISS for similarity search
- python-dotenv for credential management

**Pipeline flow**
1. PDFs in `pdfs/` are loaded page-by-page.
2. Pages are split into ~1000-character chunks with 200-character
   overlap.
3. Each chunk is embedded via Azure OpenAI.
4. Embeddings are stored in a local FAISS index.
5. A query is embedded, FAISS returns the top-K nearest chunks, and
   those chunks are passed to GPT for a grounded answer.

## 3. Metrics
*(Fill in after running the pipeline on your PDFs)*

| Metric                       | Value |
|------------------------------|-------|
| Number of PDFs ingested      |       |
| Total pages                  |       |
| Total chunks                 |       |
| Average chunk size (chars)   |       |
| Chunk size setting           | 1000  |
| Chunk overlap                | 200   |
| Top-K retrieved              | 3     |

**Sample query**
> "What is the main objective described in the document?"

**Top retrieved chunk (preview)**
> *(paste the first result printed by the script)*

**GPT-generated answer**
> *(paste the final answer from the RetrievalQA chain)*

## 4. Conclusion
**Insights gained**
- Chunk size and overlap meaningfully affect retrieval quality. Too
  small and context is lost; too large and the embedding becomes
  diluted.
- FAISS is fast and easy to use for medium-sized corpora and runs
  entirely offline once embeddings are computed.
- Saving the FAISS index avoids repeatedly paying the embedding cost.

**Issues faced**
- *(e.g., PDF parsing artifacts, rate limits, deployment name typos)*

**Possible improvements**
- Try semantic chunking instead of character-based splitting.
- Add a re-ranker (e.g., Cohere Rerank or a cross-encoder) on top of
  FAISS.
- Add metadata filters (by document name, page range, etc.).
- Replace FAISS with a hosted vector DB (Pinecone, Chroma) for
  multi-user setups.
- Add evaluation with a labelled question/answer set to measure
  retrieval precision.

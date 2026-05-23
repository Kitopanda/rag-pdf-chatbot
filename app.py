import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores import FAISS

# =========================
# Load Environment Variables
# =========================

load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")

# =========================
# Streamlit Config
# =========================

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG PDF Chatbot")

st.write("Upload PDFs and ask questions from them.")

# =========================
# Upload PDFs
# =========================

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type="pdf",
    accept_multiple_files=True
)

# =========================
# Create Embeddings Model
# =========================

embeddings = AzureOpenAIEmbeddings(
    azure_deployment=EMBEDDING_DEPLOYMENT,
    openai_api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY
)

# =========================
# Create Chat Model
# =========================

llm = AzureChatOpenAI(
    azure_deployment=CHAT_DEPLOYMENT,
    openai_api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    temperature=0
)

# =========================
# Process PDFs
# =========================

if uploaded_files:

    all_documents = []

    os.makedirs("uploads", exist_ok=True)

    with st.spinner("Processing PDFs..."):

        for uploaded_file in uploaded_files:

            file_path = os.path.join(
                "uploads",
                uploaded_file.name
            )

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(file_path)

            documents = loader.load()

            all_documents.extend(documents)

        # =========================
        # Chunk Documents
        # =========================

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = text_splitter.split_documents(all_documents)

        # =========================
        # Create Vector Store
        # =========================

        vectorstore = FAISS.from_documents(
            chunks,
            embeddings
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )

    st.success("PDFs processed successfully!")

    # =========================
    # Ask Question
    # =========================

    user_query = st.text_input(
        "Ask a question about your PDFs:"
    )

    if user_query:

        with st.spinner("Thinking..."):

            retrieved_docs = retriever.invoke(user_query)

            context = "\n\n".join(
                [doc.page_content for doc in retrieved_docs]
            )

            prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{user_query}
"""

            response = llm.invoke(prompt)

            st.subheader("Answer")

            st.write(response.content)

            st.subheader("Retrieved Chunks")

            for i, doc in enumerate(retrieved_docs):

                with st.expander(f"Chunk {i+1}"):

                    st.write(doc.page_content)
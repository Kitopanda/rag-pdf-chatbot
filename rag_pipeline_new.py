import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")

print("\n========== ENV DEBUG ==========")
print("ENDPOINT:", AZURE_OPENAI_ENDPOINT)
print("API VERSION:", AZURE_OPENAI_API_VERSION)
print("EMBEDDING DEPLOYMENT:", EMBEDDING_DEPLOYMENT)
print("CHAT DEPLOYMENT:", CHAT_DEPLOYMENT)
print("================================\n")

# Validate environment variables
required_vars = {
    "AZURE_OPENAI_API_KEY": AZURE_OPENAI_API_KEY,
    "AZURE_OPENAI_ENDPOINT": AZURE_OPENAI_ENDPOINT,
    "AZURE_OPENAI_API_VERSION": AZURE_OPENAI_API_VERSION,
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": EMBEDDING_DEPLOYMENT,
    "AZURE_OPENAI_CHAT_DEPLOYMENT": CHAT_DEPLOYMENT
}

for key, value in required_vars.items():
    if not value:
        raise Exception(f"Missing environment variable: {key}")

# Load PDFs
pdf_folder = "pdfs"

if not os.path.exists(pdf_folder):
    raise Exception("The 'pdfs' folder does not exist.")

documents = []

for file in os.listdir(pdf_folder):

    if file.endswith(".pdf"):

        pdf_path = os.path.join(pdf_folder, file)

        print(f"Loading PDF: {file}")

        loader = PyPDFLoader(pdf_path)

        documents.extend(loader.load())

print(f"\nLoaded {len(documents)} pages.")

# Chunk documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")

if len(chunks) == 0:
    raise Exception("No chunks were created. Please check your PDFs.")

avg_chunk_size = sum(len(chunk.page_content) for chunk in chunks) / len(chunks)

print(f"Average chunk size: {avg_chunk_size:.2f} characters")

# Create embeddings
print("\nCreating embeddings...")

embeddings = AzureOpenAIEmbeddings(
    azure_deployment=EMBEDDING_DEPLOYMENT,
    openai_api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY
)

print("Embedding object created successfully.")

# Create FAISS vector store
vectorstore = FAISS.from_documents(chunks, embeddings)

vectorstore.save_local("faiss_index")

print("\nFAISS index saved successfully.")

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Create chat model
llm = AzureChatOpenAI(
    azure_deployment=CHAT_DEPLOYMENT,
    openai_api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    temperature=0
)

# Sample query
query = "What is the main objective described in the documents?"

print("\nRunning test query...\n")

retrieved_docs = retriever.invoke(query)

context = "\n\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

response = llm.invoke(prompt)

print("\nQUESTION:")
print(query)

print("\nANSWER:")
print(response.content)
# ReqMind — RAG-Based Requirements Engineering Assistant

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import hashlib
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
# Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_NAME = os.getenv("LLM_NAME")

DATA_DIR = Path("data")


# Task 1: Load PDF documents
# Ingestion component
def load_documents():
    documents = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError("No PDF files found in data/")

    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()

        documents.extend(pages)

    print(f"Total PDF files loaded: {len(pdf_files)}")
    print(f"Total document pages loaded: {len(documents)}")

    return documents

# Task 2: Split documents into chunks
# Transformation component
def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    print(f"\nTotal chunks created: {len(chunks)}")

    print("\nFirst chunk preview (500 characters):")
    print(chunks[0].page_content[:500])

    return chunks
# Task 3: Create embeddings and vector store
# Transformation and loading components
def create_vector_store(chunks):

    print("\nCreating embeddings...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Generate unique SHA-256 IDs
    ids = [
        hashlib.sha256(
            f"{i}:{chunk.page_content}".encode("utf-8")
        ).hexdigest()
        for i, chunk in enumerate(chunks)
    ]

    # Create and persist the Chroma vector store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=ids,
        collection_name="reqmind_requirements",
        persist_directory="./chroma_db"
    )

    print("Vector store ready for retrieval")

    return vector_store
# Task 4: Set up retrieval and language model
# Inference pipeline
def create_rag_chain(vector_store):

    print("\nSetting up retriever and language model...")

    # Retrieve the three most relevant chunks
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # Initialize the Groq language model
    llm = ChatGroq(
        model=LLM_NAME,
        api_key=GROQ_API_KEY,
        temperature=0
    )

    # Prompt template
    prompt = ChatPromptTemplate.from_template("""
You are ReqMind, an AI assistant for System Requirements Engineering.

Answer the user's question using ONLY the provided context.

If the answer cannot be found in the context, respond:
"I cannot find this information in the provided requirements document."

Context:
{context}

Question:
{input}

Answer:
""")

    # Combine retrieved documents with the LLM
    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    # Connect retriever to document chain
    rag_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    print("RAG chain successfully created")

    return rag_chain
# Task 5: Interactive RAG chatbot
# Client / Frontend component
def run_chatbot(rag_chain):

    print("\n===== Welcome to ReqMind =====")
    print("Ask questions about your system requirements.")
    print("Type 'exit' to close the chatbot.")

    while True:
        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            print("Thank you for using ReqMind. Goodbye!")
            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:
            response = rag_chain.invoke({
                "input": question
            })

            print("\nReqMind Answer:")
            print(response["answer"])

            print("\nSources retrieved:")
            for index, document in enumerate(
                response.get("context", []), start=1
            ):
                source = os.path.basename(
                    document.metadata.get("source", "Unknown")
                )
                page = document.metadata.get("page", 0) + 1

                print(f"{index}. {source} - Page {page}")

        except Exception as error:
            print(f"\nError processing question: {error}") 
if __name__ == "__main__":
    print("===== ReqMind RAG Chatbot =====")

    documents = load_documents()

    chunks = split_documents(documents)

    vector_store = create_vector_store(chunks)

    rag_chain = create_rag_chain(vector_store)

    run_chatbot(rag_chain)
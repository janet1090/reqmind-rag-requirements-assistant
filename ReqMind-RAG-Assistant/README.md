# ReqMind — Requirements Engineering Assistant

ReqMind is a Python prototype that uses Retrieval-Augmented Generation (RAG) to answer questions about software requirements documents. It retrieves relevant sections from a PDF and uses them as context for an AI-generated answer.

## How it works

1. Loads PDF documents from the `data` folder.
2. Splits the text into smaller chunks.
3. Creates embeddings using Hugging Face and stores them in ChromaDB.
4. Retrieves relevant chunks for each question.
5. Uses a Groq language model to generate an answer and displays the source pages.

## Technologies

- Python and LangChain
- ChromaDB
- Hugging Face `all-MiniLM-L6-v2` embeddings
- Groq API
- PyPDF

## Architecture

![ReqMind architecture](architecture-diagram.png)

![ReqMind UML component diagram](uml-component-diagram.png)

## Setup

1. Install the required packages:

   ```bash
   pip install python-dotenv langchain-community langchain-text-splitters langchain-huggingface langchain-groq langchain-core langchain-classic chromadb sentence-transformers pypdf
   ```

2. Create a folder named `data` inside the project folder and put `sample_requirements.pdf` inside it.
3. Copy `.env.example` to a new file named `.env`. Add your own Groq API key to `.env`.
4. Run the application:

   ```bash
   python reqmind.py
   ```

5. Ask a question about the document. Type `exit` to close the program.

## Project walkthrough

[Watch the ReqMind video on YouTube](https://youtu.be/GPDaD_-hPpw)

## Project status

This is an educational prototype. Answers depend on the information retrieved from the supplied document and should be checked against the original source.

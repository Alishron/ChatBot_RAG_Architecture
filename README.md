
📄 Local RAG System (Retrieval-Augmented Generation)

![alt text](image.png)

A fully local Retrieval-Augmented Generation (RAG) system that answers user questions strictly from provided documents, built using free and open-source tools only.

This project is part of an AI Engineer learning roadmap and demonstrates real-world RAG architecture with persistent vector storage and local LLM inference.


🚀 Project Overview
Goal:
Build a local RAG system that:
Reads documents from a folder
Stores semantic embeddings persistently
Answers user queries using retrieved context only
Avoids hallucinations
Uses no paid APIs and no fine-tuning

🧠 How It Works (High-Level)
Document Ingestion (one-time)
Load PDF and TXT files
Split text into overlapping chunks
Generate embeddings
Store embeddings in a persistent vector database
Query Time
Convert user question into an embedding
Retrieve top-k relevant chunks
Inject retrieved context into a constrained prompt
Generate an answer using a local LLM
If the answer is not found in the documents, the system responds clearly:
“The information is not available in the provided documents.”

📁 Project Structure
rag_project/
│
├── docs/                 # Source documents (PDF, TXT)
│   ├── file1.pdf
│   ├── file2.txt
│
├── chroma_db/             # Persistent vector database (auto-created)
│
├── ingest.py              # One-time document ingestion
├── query.py               # Question-answering script
├── requirements.txt
└── README.md

🛠️ Tech Stack (100% Free)
Component	Tool
Language	Python
Embeddings	sentence-transformers
Vector DB	Chroma (persistent)
LLM	Ollama (local inference)


🎯 What This Project Demonstrates

Real-world RAG architecture

Vector database persistence

Local LLM inference

Hallucination-controlled QA

Clean separation of ingestion and querying

This project reflects industry-grade RAG fundamentals, not demo-level experimentation.
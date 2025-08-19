FastAPI Cohere RAG Chatbot

This project is an intelligent chatbot system built with FastAPI, Cohere, FAISS, and pgvector (PostgreSQL).
It implements Retrieval-Augmented Generation (RAG) with a dual retrieval strategy (FAISS + pgvector fallback) to provide context-aware answers from a knowledge base.

Features

FastAPI Backend for serving chat endpoints

Cohere LLM for natural language understanding and response generation

FAISS Vector Store for fast in-memory similarity search

PostgreSQL + pgvector as persistent storage and fallback retrieval

LangChain Text Splitter for efficient chunking of knowledge documents

Chat History Memory for conversational continuity

System + User + Chatbot roles for structured dialogue flow

Requirements

Python 3.10+

PostgreSQL with pgvector extension enabled

Cohere API key

# 📚 Ask Your Documents

A chatbot that answers questions about your own files and shows its sources.
Runs fully **offline** on your computer using a local AI model.

## Features
- Upload PDF, Word, PowerPoint, text, and Markdown files
- Answers cite the page, slide, or section they came from
- Follow-up questions work ("explain that more simply")
- Manage your document library from the sidebar
- No internet or API key needed after setup

## How it works (RAG)
1. Files are split into small chunks
2. Each chunk is turned into an embedding and stored in Chroma
3. A question retrieves the most relevant chunks
4. A local model writes the answer using only those chunks

## Tech stack
Python, Streamlit, Chroma, Ollama (llama3.2:3b + nomic-embed-text), pypdf

## Setup
1. Install [Ollama](https://ollama.com) and download the models:
   ```
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
2. Install dependencies:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the app:
   ```
   streamlit run app.py
   ```

## Screenshots
[add 2-3 screenshots here]

## What I learned
[2-3 sentences: what was hard, what you'd improve]

## Limitations
- Scanned PDFs and images aren't supported yet
- Small local models can make mistakes, so check the sources
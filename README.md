# AI RAG Document Assistant

An AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG).

## Project Overview

AI RAG Document Assistant allows users to upload documents and ask questions. It retrieves relevant information from uploaded documents and generates context-aware answers using a Large Language Model.

## Features

- Upload PDF, TXT and DOCX documents.
- Multiple document processing.
- Text chunking and embedding generation.
- Semantic search using ChromaDB.
- Hybrid search using semantic search and BM25.
- Query expansion.
- Cross-encoder reranking.
- Context-aware answer generation using Ollama.
- Source identification.
- Chat history.
- Retrieval and performance evaluation.

## Technologies Used

- Python
- Streamlit
- LangChain
- ChromaDB
- Hugging Face Sentence Transformers
- Ollama (Llama 3.2)
- BM25
- Cross-Encoder

## Project Structure

```text
AI-RAG-Document-Assistant/
│
├── data/
├── src/
│   ├── ingestion/
│   ├── processing/
│   ├── vectorstore/
│   ├── main.py
│   ├── retriever.py
│   ├── generator.py
│   ├── reranker.py
│   ├── query_expander.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_answers.py
│   └── evaluate_performance.py
│
├── vectorstore/
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Install and start Ollama, and ensure the Llama 3.2 model is available:

```bash
ollama pull llama3.2
```

5. Run the application:

```bash
streamlit run app.py
```

## Evaluation

The project includes separate scripts for:

- Retrieval evaluation
- Answer quality inspection
- Performance evaluation

## Future Improvements

- Improve retrieval accuracy.
- Add support for more document formats.
- Add automated answer evaluation.
- Improve error handling and user experience.

## Author

**Arvind Bhagat**

GitHub: https://github.com/arvindbhagat21

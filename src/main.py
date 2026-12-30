from pathlib import Path

from ingestion.loaders.document_loader import load_document
from processing.chunking.text_chunker import chunk_documents
from processing.embedding.embedder import create_embeddings
from vectorstore.chroma_store import create_vector_store
from retriever import retrieve_documents, hybrid_search
from generator import generate_answer
from reranker import create_reranker, rerank_documents

def process_document(file_paths):
    if isinstance(file_paths, (str, Path)):
        file_paths = [file_paths]

    documents = []

    for file_path in file_paths:
        loaded = load_document(file_path)
        documents.extend(loaded)

    print(f"Loaded documents: {len(documents)}")

    chunks = chunk_documents(documents)
    print(f"Created chunks: {len(chunks)}")

    embeddings = create_embeddings()
    print("Embeddings model loaded.")

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    print("Vector database created successfully.")

    return vector_store


def ask_question(vector_store, question, metadata_filter=None):
    retrieved_documents = hybrid_search(
    vector_store,
    question,
    metadata_filter=metadata_filter
)

    reranker = create_reranker()

    retrieved_documents = rerank_documents(
        question,
        retrieved_documents,
        reranker,
        top_n=4
    )

    answer = generate_answer(
        question,
        retrieved_documents
    )

    return answer, retrieved_documents

if __name__ == "__main__":
    sample_file = Path("data/sample.txt")

    vector_store = process_document(sample_file)

    question = "What is Retrieval-Augmented Generation?"
    answer, retrieved_documents = ask_question(vector_store, question)

    print("\nQuestion:", question)
    print("\nAnswer:", answer)
    print("\nSources:")
    for doc in retrieved_documents:
        print(f"  - {doc['metadata'].get('source', 'Unknown')}")
        print(f"   Semantic Rank: {doc['semantic_rank']}")
        print(f"   Keyword Rank: {doc['keyword_rank']}")
        print(f"   Hybrid Score: {doc['hybrid_score']:.4f}")
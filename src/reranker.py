from sentence_transformers import CrossEncoder


def create_reranker():
    reranker = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    return reranker


def rerank_documents(question, documents, reranker, top_n=4):
    if not documents:
        return []

    pairs = [
        (question, document["content"])
        for document in documents
    ]

    scores = reranker.predict(pairs)

    for document, score in zip(documents, scores):
        document["rerank_score"] = float(score)

    reranked_documents = sorted(
        documents,
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return reranked_documents[:top_n]
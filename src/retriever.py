from rank_bm25 import BM25Okapi
from query_expander import expand_query
def retrieve_documents(vector_store, question, k=6):

    """
    Retrieve the most relevant document chunks for a user question.
    """

    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    retrieved_documents = []
    score_threshold = 2.0
    for rank, (document, score) in enumerate(results, start=1):
                if score <= score_threshold:
                 retrieved_documents.append({
            "content": document.page_content,
            "metadata": document.metadata,
            "rank": rank,
            "distance_score": float(score)
        })

    return retrieved_documents

def hybrid_search(vector_store, question, k=6, metadata_filter=None):
    expanded_queries = expand_query(question)
    all_queries = [question] + expanded_queries
    semantic_results = []
    seen_documents = set()

    for search_query in all_queries:
        query_results = vector_store.similarity_search(
    search_query,
    k=k * 2,
    filter=metadata_filter
)

        for doc in query_results:
            if doc.page_content not in seen_documents:
                seen_documents.add(doc.page_content)
                semantic_results.append(doc)

        if not semantic_results:
            return []

        documents = [
            doc.page_content for doc in semantic_results
        ]

        tokenized_documents = [
            doc.lower().split() for doc in documents
        ]

        bm25 = BM25Okapi(tokenized_documents)

        tokenized_question = question.lower().split()

        keyword_scores = bm25.get_scores(tokenized_question)

        keyword_rankings = sorted(
            range(len(keyword_scores)),
            key=lambda index: keyword_scores[index],
            reverse=True
        )

        keyword_ranks = {
            index: rank + 1
            for rank, index in enumerate(keyword_rankings)
        }

        hybrid_results = []

        for index, document in enumerate(semantic_results):

            semantic_rank = index + 1
            keyword_rank = keyword_ranks[index]

            hybrid_score = (
                1 / (60 + semantic_rank)
                + 1 / (60 + keyword_rank)
            )

            hybrid_results.append({
                "content": document.page_content,
                "metadata": document.metadata,
                "semantic_rank": semantic_rank,
                "keyword_rank": keyword_rank,
                "hybrid_score": hybrid_score
            })

        hybrid_results.sort(
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        return hybrid_results[:k]
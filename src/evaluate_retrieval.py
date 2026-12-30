import json
import re

from processing.embedding.embedder import create_embeddings
from vectorstore.chroma_store import load_vector_store
from retriever import hybrid_search


def tokenize(text):
    return set(re.findall(r"\b[a-zA-Z0-9]+\b", text.lower()))


def evaluate_retrieval():
    with open(
        "data/rag_test_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        test_data = json.load(file)

    embeddings = create_embeddings()
    vector_store = load_vector_store(embeddings)

    total_score = 0

    for index, test in enumerate(test_data, start=1):
        question = test["question"]
        expected_answer = test["expected_answer"]

        retrieved_documents = hybrid_search(
            vector_store,
            question,
            k=6
        )

        expected_words = tokenize(expected_answer)

        retrieved_text = " ".join(
            document.get("content", "")
            for document in retrieved_documents
        )

        retrieved_words = tokenize(retrieved_text)

        if expected_words:
            score = (
                len(expected_words & retrieved_words)
                / len(expected_words)
            ) * 100
        else:
            score = 0

        total_score += score

        print(f"\nTest {index}: {question}")
        print(f"Retrieved Documents: {len(retrieved_documents)}")
        print(f"Retrieval Accuracy: {score:.2f}%")

    average_score = total_score / len(test_data)

    print("\n----------------------------")
    print(f"Average Retrieval Accuracy: {average_score:.2f}%")
    print("----------------------------")


if __name__ == "__main__":
    evaluate_retrieval()
import json

from processing.embedding.embedder import create_embeddings
from vectorstore.chroma_store import load_vector_store
from main import ask_question


def evaluate_answers():
    with open(
        "data/rag_test_dataset.json",
        "r",
        encoding="utf-8"
    ) as file:
        test_data = json.load(file)

    embeddings = create_embeddings()
    vector_store = load_vector_store(embeddings)

    for index, test in enumerate(test_data, start=1):
        question = test["question"]
        expected_answer = test["expected_answer"]

        answer, retrieved_documents = ask_question(
            vector_store,
            question
        )

        print("\n" + "=" * 60)
        print(f"TEST {index}")
        print("=" * 60)

        print("\nQuestion:")
        print(question)

        print("\nExpected Answer:")
        print(expected_answer)

        print("\nAI Generated Answer:")
        print(answer)

        print("\nRetrieved Sources:")

        seen_sources = set()

        for document in retrieved_documents:
                source = document.get(
                    "metadata", {}
                ).get("source", "Unknown")

                if source not in seen_sources:
                    print("-", source)
                    seen_sources.add(source)
if __name__ == "__main__":
    evaluate_answers()
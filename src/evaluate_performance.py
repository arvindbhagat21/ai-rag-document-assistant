import time

from main import process_document, ask_question


def measure_performance(file_paths, questions):
    print("\n========== RAG PERFORMANCE REPORT ==========")

    start_time = time.perf_counter()

    vector_store = process_document(file_paths)

    indexing_time = time.perf_counter() - start_time

    print(f"\nDocument Indexing Time: {indexing_time:.2f} seconds")

    total_response_time = 0

    for index, question in enumerate(questions, start=1):
        start_time = time.perf_counter()

        answer, retrieved_documents = ask_question(
            vector_store,
            question
        )

        response_time = time.perf_counter() - start_time
        total_response_time += response_time

        print(f"\nTest {index}: {question}")
        print(f"Response Time: {response_time:.2f} seconds")
        print(f"Retrieved Documents: {len(retrieved_documents)}")
        print(f"Answer Generated: {'Yes' if answer else 'No'}")

    average_response_time = total_response_time / len(questions)

    print("\n========== SUMMARY ==========")
    print(f"Indexing Time: {indexing_time:.2f} seconds")
    print(f"Average Response Time: {average_response_time:.2f} seconds")


if __name__ == "__main__":
    file_paths = [
        "data/sample.txt",
        "data/AI_Applications_Sample.txt"
    ]

    questions = [
        "What is Retrieval-Augmented Generation?",
        "What are the practical applications of Artificial Intelligence?",
        "How does RAG work?",
        "What is ChromaDB used for?",
        "What are embeddings in AI?"
    ]

    measure_performance(file_paths, questions)
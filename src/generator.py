from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM


def generate_answer(question, retrieved_documents):
    context_parts = []
    seen_chunks = set()
    seen_sources = set()
    remaining_chars = 12000

    for document in retrieved_documents:
        content = document.get("content", "").strip()

        if not content or content in seen_chunks:
            continue

        seen_chunks.add(content)

        source = document.get("metadata", {}).get(
            "source", "Unknown"
        )

        content = content[:remaining_chars]

        if source not in seen_sources:
            context_parts.append(
                f"Source: {source}\n{content}"
            )
            seen_sources.add(source)
        else:
            context_parts.append(content)

        remaining_chars -= len(content)

        if remaining_chars <= 0:
            break

    context = "\n\n".join(context_parts)

    prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful AI research assistant.

        Answer the question using the provided context.
        Carefully read all the context before answering.
        Give a clear and direct answer.
        Do not invent facts or information.
        If the answer is not present in the context,
        say so honestly.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    llm = OllamaLLM(model="llama3.2")

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": question
    })

    return response
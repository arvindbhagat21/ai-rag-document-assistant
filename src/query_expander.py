from langchain_ollama import OllamaLLM


def expand_query(question):
    llm = OllamaLLM(model="llama3.2", temperature=0)

    prompt = f"""
    You are an expert search query generator.

    Generate exactly 3 alternative search queries.
    Each query must preserve the exact meaning of the original question.
    Do not introduce unrelated words or topics.
    Do not add numbering or explanations.

    Original question: {question}

    Alternative queries:
    """

    response = llm.invoke(prompt)

    queries = [
        line.strip("- 123456789.")
        for line in response.splitlines()
        if line.strip()
    ]

    return queries[:3]
from src.llm import get_llm

# Initialize Ollama
llm = get_llm(
    provider="ollama",
    model_name="gemma3:1b",
    temperature=0.7
)

# Ask a question
response = llm.invoke("What is Python?")

# Print response
print(response.content)
from src.document_loader import load_txt
from src.text_splitter import split_documents
from src.retriever import get_retriever
from src.llm import get_llm
from src.rag_chain import create_rag_chain

# Load document
documents = load_txt("documents/python_notes.txt")

# Split document
chunks = split_documents(documents)

# Create retriever
retriever = get_retriever(chunks)

# Initialize LLM
llm = get_llm(
    provider="ollama",
    model_name="gemma3:1b",
    temperature=0.7
)

# Create RAG chain
rag_chain = create_rag_chain(retriever, llm)

# Ask question
question = "Who created Python?"

# Generate answer
response = rag_chain(question)

print("\nQuestion:", question)
print("\nAnswer:", response)
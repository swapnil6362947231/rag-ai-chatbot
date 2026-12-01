from src.document_loader import load_txt
from src.text_splitter import split_documents
from src.retriever import get_retriever

# Load document
documents = load_txt("documents/python_notes.txt")

# Split document
chunks = split_documents(documents)

# Create retriever
retriever = get_retriever(chunks)

# Ask a question
question = "Who created Python?"

# Retrieve relevant documents
results = retriever.invoke(question)

# Display results
for i, doc in enumerate(results):
    print(f"\nDocument {i+1}:")
    print(doc.page_content)
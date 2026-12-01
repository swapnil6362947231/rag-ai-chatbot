from src.document_loader import load_txt
from src.text_splitter import split_documents
from src.vector_database import create_vector_db

# Step 1: Load document
documents = load_txt("documents/python_notes.txt")

# Step 2: Split document
chunks = split_documents(documents)

# Step 3: Store chunks in ChromaDB
vector_db = create_vector_db(chunks)

print("Documents successfully stored in ChromaDB!")
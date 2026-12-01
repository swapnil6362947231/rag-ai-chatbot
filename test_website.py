from src.document_loader import load_website
from src.text_splitter import split_documents
from src.retriever import get_retriever


from src.document_loader import load_website

url = "https://www.w3schools.com/java/java_variables.asp"

documents = load_website(url)

print(documents[0].page_content[:3000])






# Split documents
chunks = split_documents(documents)

print("Total Chunks:", len(chunks))


# Create retriever
retriever = get_retriever(chunks)





question = "What is the syntax for declaring a Java variable?"

results = retriever.invoke(question)

for i, doc in enumerate(results):
    print(f"\nRetrieved Chunk {i+1}")
    print(doc.page_content)
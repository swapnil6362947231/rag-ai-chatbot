
from src.document_loader import load_txt
from src.text_splitter import split_documents


# Load documents
documents = load_txt("documents/python_notes.txt")


# Split documents
chunks = split_documents(documents)


# Print chunks
print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks):

    print(f"\nChunk {i+1}")

    print(chunk.page_content)

    print("Metadata:", chunk.metadata)

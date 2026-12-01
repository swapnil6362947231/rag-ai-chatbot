import shutil
from langchain_chroma import Chroma
from src.embeddings import get_embeddings

def create_vector_db(chunks):

    # Delete old vector database
    shutil.rmtree("./vectorstore", ignore_errors=True)

    # Create fresh embeddings
    embeddings = get_embeddings()

    # Store new chunks
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./vectorstore"
    )

    return vector_db
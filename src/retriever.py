from src.vector_database import create_vector_db

def get_retriever(chunks):
    vector_db = create_vector_db(chunks)

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever
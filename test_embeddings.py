from src.embeddings import get_embeddings

embeddings = get_embeddings()

text = "Python is a programming language."

vector = embeddings.embed_query(text)

print("Vector Length:", len(vector))
print("First 5 Values:", vector[:5])
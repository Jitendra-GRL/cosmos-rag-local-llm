# Save as test_embedding.py
from langchain_ollama import OllamaEmbeddings
import os

embeddings = OllamaEmbeddings(model=os.environ["EMBEDDINGS_MODEL"])
text = "Test embedding generation"
embedding = embeddings.embed_query(text)
print(f"Embedding length: {len(embedding)}, Sample: {embedding[:5]}")
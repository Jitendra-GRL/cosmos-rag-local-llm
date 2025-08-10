from azure.cosmos import CosmosClient, PartitionKey
from langchain_ollama import OllamaEmbeddings
import urllib3
import os

# Disable SSL warnings for emulator use
urllib3.disable_warnings()

# Environment variables or defaults
database_name = os.getenv("DATABASE_NAME", "rag_local_llm_db")
container_name = os.getenv("CONTAINER_NAME", "docs")
embedding_model = os.getenv("EMBEDDINGS_MODEL", "mxbai-embed-large")

# Cosmos DB Emulator credentials
cosmos_client = CosmosClient(
    "https://localhost:8081/",
    credential="C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw==",
    connection_verify=False,
)

# Initialize database and container
database = cosmos_client.create_database_if_not_exists(id=database_name)
container = database.create_container_if_not_exists(
    id=container_name,
    partition_key=PartitionKey(path="/id"),
    offer_throughput=1000,
)

# Sample texts to embed and insert
documents = [
    {"id": "doc1", "text": "This document discusses vector embeddings and policies.", "metadata": {"source": "example1"}},
    {"id": "doc2", "text": "Embedding vectors are useful in semantic search systems.", "metadata": {"source": "example2"}},
    {"id": "doc3", "text": "Cosmos DB supports vector indexing using the quantized flat index type.", "metadata": {"source": "example3"}},
]

# Initialize embedding model
embedder = OllamaEmbeddings(model=embedding_model)

# Embed and insert each document
for doc in documents:
    embedding = embedder.embed_query(doc["text"])
    doc["embedding"] = embedding  # Add embedding
    container.upsert_item(doc)

print(f"✅ Inserted {len(documents)} documents into Cosmos DB container '{container_name}'")

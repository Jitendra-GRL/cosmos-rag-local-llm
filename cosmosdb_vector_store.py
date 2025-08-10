from langchain_ollama import OllamaEmbeddings
from azure.cosmos import CosmosClient, PartitionKey
from langchain_azure_ai.vectorstores.azure_cosmos_db_no_sql import (
    AzureCosmosDBNoSqlVectorSearch,
)
from azure.identity import DefaultAzureCredential
import os
import logging
import urllib3

# Set up logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# Validate required environment variables
required_env_vars = ["DATABASE_NAME", "CONTAINER_NAME", "EMBEDDINGS_MODEL"]
missing_vars = [var for var in required_env_vars if not os.environ.get(var)]
if missing_vars:
    raise ValueError(
        f"Missing required environment variables: {', '.join(missing_vars)}"
    )

# Check for COSMOS_DB_URL only if not using emulator
use_emulator = os.environ.get("USE_EMULATOR", "false").lower() == "true"
if not use_emulator and not os.environ.get("COSMOS_DB_URL"):
    raise ValueError(
        "Missing required environment variable: COSMOS_DB_URL (or set USE_EMULATOR=true)"
    )

database_name = os.environ["DATABASE_NAME"]
container_name = os.environ["CONTAINER_NAME"]
partition_key = PartitionKey(path="/id")
embeddings_model_name = os.environ["EMBEDDINGS_MODEL"]
embedding_dimensions = int(os.environ.get("EMBEDDING_DIMENSIONS", "1024"))

cosmos_container_properties = {"partition_key": partition_key, "offer_throughput": 1000}

indexing_policy = {
    "indexingMode": "consistent",
    "includedPaths": [{"path": "/*"}],
    "excludedPaths": [{"path": '/"_etag"/?'}],
    "vectorIndexes": [{"path": "/embedding", "type": "quantizedFlat"}],
}

vector_embedding_policy = {
    "vectorEmbeddings": [
        {
            "path": "/embedding",
            "dataType": "float32",
            "distanceFunction": "cosine",
            "dimensions": embedding_dimensions,
        }
    ]
}

text_key = "text"
embedding_key = "embedding"
metadata_key = "metadata"

# In cosmosdb_vector_store.py, update the patched_search function
def patched_search(query, k=5, **kwargs):
    logger.debug(f"Query: {query}, k: {k}, vector_search_fields: {store.vector_search_fields}, kwargs: {kwargs}")
    return original_search(query, k, **kwargs)


def get_instance(create_container: bool = False) -> AzureCosmosDBNoSqlVectorSearch:
    logger.info(f"Using database: {database_name}, container: {container_name}")
    logger.info(
        f"Using embedding model: {embeddings_model_name} with dimensions: {embedding_dimensions}"
    )

    try:
        if use_emulator:
            logger.info("Using Cosmos DB Emulator")
            urllib3.disable_warnings()

            cosmos_client = CosmosClient(
                "https://localhost:8081/",
                "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw==",
                connection_verify=False,
            )
        else:
            cosmos_db_url = os.environ["COSMOS_DB_URL"]
            cosmos_client = CosmosClient(
                cosmos_db_url, credential=DefaultAzureCredential()
            )

        embeddings = OllamaEmbeddings(model=embeddings_model_name)

        vector_fields = {
            "text_field": text_key,
            "embedding_field": embedding_key,
            "vector_field": "/embedding"
        }

        store = AzureCosmosDBNoSqlVectorSearch(
            database_name=database_name,
            container_name=container_name,
            embedding=embeddings,
            cosmos_client=cosmos_client,
            vector_search_fields=vector_fields,
            metadata_key=metadata_key,
            create_container=create_container,
            indexing_policy=indexing_policy,
            vector_embedding_policy=vector_embedding_policy,
            cosmos_container_properties=cosmos_container_properties,
            cosmos_database_properties={},
            full_text_search_enabled=False,
        )

        # Patch the attribute manually
        store.vector_search_fields = vector_fields

        # Debug: Log a sample query result
        container = cosmos_client.get_database_client(database_name).get_container_client(container_name)
        items = list(container.read_all_items())
        if items:
            logger.debug(f"Sample document keys: {items[0].keys()}")

        # Create a more targeted fix for the KeyError: 'text' issue
        original_execute_query = store._execute_query
        
        def patched_execute_query(self, query, search_type, parameters, with_embedding, projection_mapping=None, threshold=0.0):
            logger.debug(f"Query being executed: {query}")
            logger.debug(f"Parameters: {parameters}")
            logger.debug(f"Projection mapping: {projection_mapping}")
            
            docs_and_scores = []
            items = list(
                self._container.query_items(
                    query=query, parameters=parameters, enable_cross_partition_query=True
                )
            )
            
            logger.debug(f"Query returned {len(items)} items")
            if items:
                logger.debug(f"First item keys: {list(items[0].keys())}")
            
            threshold = threshold or 0.0
            for item in items:
                metadata = item.pop(self._metadata_key, {})
                score = 0.0
                if search_type in [
                    "vector",
                    "hybrid", 
                    "vector_score_threshold",
                    "hybrid_score_threshold",
                ]:
                    score = item["SimilarityScore"]
                    if with_embedding:
                        metadata[self._vector_search_fields["embedding_field"]] = item[
                            self._vector_search_fields["embedding_field"]
                        ]

                    if (
                        search_type in ["vector_score_threshold", "hybrid_score_threshold"]
                        and score <= threshold
                    ):
                        continue

                    if (
                        projection_mapping
                        and self._vector_search_fields["text_field"] in projection_mapping
                    ):
                        text_key = projection_mapping[
                            self._vector_search_fields["text_field"]
                        ]
                    else:
                        text_key = self._vector_search_fields["text_field"]
                    
                    # Fix: Handle the library's bug where it aliases text field as 'description'
                    if text_key not in item:
                        logger.debug(f"Expected text field '{text_key}' not found in item. Available keys: {list(item.keys())}")
                        # The LangChain library has a bug where it aliases the text field as 'description'
                        if 'description' in item:
                            text_key = 'description'
                            logger.debug(f"Using 'description' field as text content")
                        else:
                            # Try other common text field names
                            for alt_key in ["page_content", "content", "text_content"]:
                                if alt_key in item:
                                    text_key = alt_key
                                    logger.debug(f"Using '{alt_key}' field as text content")
                                    break
                            else:
                                logger.error(f"No text field found in item: {list(item.keys())}")
                                continue
                    
                    text = item[text_key]

                    if projection_mapping:
                        for key, alias in projection_mapping.items():
                            if key == self._vector_search_fields["text_field"]:
                                continue
                            metadata[alias] = item[alias]
                    else:
                        metadata["id"] = item["id"]
                    docs_and_scores.append(
                        (Document(page_content=text, metadata=metadata), score)
                    )
                else:
                    if (
                        projection_mapping
                        and self._vector_search_fields["text_field"] in projection_mapping
                    ):
                        text_key = projection_mapping[
                            self._vector_search_fields["text_field"]
                        ]
                    else:
                        text_key = self._vector_search_fields["text_field"]
                    
                    # Fix: Handle the library's bug where it aliases text field as 'description'  
                    if text_key not in item:
                        logger.debug(f"Expected text field '{text_key}' not found in item. Available keys: {list(item.keys())}")
                        # The LangChain library has a bug where it aliases the text field as 'description'
                        if 'description' in item:
                            text_key = 'description'
                            logger.debug(f"Using 'description' field as text content")
                        else:
                            # Try other common text field names
                            for alt_key in ["page_content", "content", "text_content"]:
                                if alt_key in item:
                                    text_key = alt_key
                                    logger.debug(f"Using '{alt_key}' field as text content")
                                    break
                            else:
                                logger.error(f"No text field found in item: {list(item.keys())}")
                                continue
                    
                    text = item[text_key]

                    if projection_mapping:
                        for key, alias in projection_mapping.items():
                            if key == self._vector_search_fields["text_field"]:
                                continue
                            metadata[alias] = item[alias]
                    else:
                        metadata["id"] = item["id"]
                    docs_and_scores.append(
                        (Document(page_content=text, metadata=metadata), score)
                    )
            return docs_and_scores

        # Replace the method with our patched version
        import types
        from langchain_core.documents import Document
        store._execute_query = types.MethodType(patched_execute_query, store)

        # Also patch similarity_search_with_score for debugging
        original_search = store.similarity_search_with_score
        def patched_search(query, k=5, **kwargs):
            logger.debug(f"Query: {query}, k: {k}, vector_search_fields: {store.vector_search_fields}")
            return original_search(query, k, **kwargs)
        store.similarity_search_with_score = patched_search

        logger.info(f"Vector search fields: {store.vector_search_fields}")
        logger.info("Successfully created instance of AzureCosmosDBNoSqlVectorSearch")
        return store

    except Exception as e:
        logger.error(
            f"Failed to create AzureCosmosDBNoSqlVectorSearch instance: {str(e)}"
        )
        raise
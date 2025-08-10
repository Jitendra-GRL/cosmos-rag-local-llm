import cosmosdb_vector_store
import sys
import logging
from typing import List, Tuple

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def search_vectors(query: str, top_k: int = 5) -> List[Tuple]:
    """Perform vector similarity search."""
    try:
        logger.debug(f'Searching top {top_k} results for query: "{query}"\n')

        store = cosmosdb_vector_store.get_instance()
        results = store.similarity_search_with_score(query=query, k=top_k)

        if not results:
            print("No results found for the query.")
            return []

        for i, (doc, score) in enumerate(results, start=1):
            logger.debug(f"Document object: {vars(doc) if hasattr(doc, '__dict__') else str(doc)}")
            content = getattr(doc, 'text', getattr(doc, 'page_content', 'No content available'))
            print(f"[{i}] Score: {score:.4f}")
            print(f"Content: {content.strip()}")
            print("=" * 80)

        return results

    except Exception as e:
        logger.error(f"Error during vector search: {str(e)}", exc_info=True)
        raise


# def search_vectors(query: str, top_k: int = 5) -> List[Tuple]:
#     """Perform vector similarity search."""
#     try:
#         logger.debug(f'Searching top {top_k} results for query: "{query}"\n')

#         store = cosmosdb_vector_store.get_instance()
#         results = store.similarity_search_with_score(query=query, k=top_k)

#         if not results:
#             print("No results found for the query.")
#             return []

#         for i, (doc, score) in enumerate(results, start=1):
#             content = getattr(doc, 'text', getattr(doc, 'page_content', 'No content available'))
#             print(f"[{i}] Score: {score:.4f}")
#             print(f"Content: {content.strip()}")
#             print("=" * 80)

#         return results

    except Exception as e:
        logger.error(f"Error during vector search: {str(e)}", exc_info=True)
        raise

def main():
    """Main function to handle command line arguments and execute search."""
    if len(sys.argv) < 2:
        print("Usage: python vector_search.py <query> [top_k]")
        print("Example: python vector_search.py 'How does a vector store work?' 10")
        sys.exit(1)

    try:
        query = sys.argv[1]
        top_k = 5

        if len(sys.argv) > 2:
            try:
                top_k = int(sys.argv[2])
                if top_k <= 0:
                    raise ValueError("top_k must be a positive integer")
            except ValueError:
                print(f"Invalid top_k value: {sys.argv[2]}. Using default value of 5.")
                top_k = 5

        search_vectors(query, top_k)

    except Exception as e:
        logger.error(f"Application error: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()

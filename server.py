# server.py

from fastmcp import FastMCP
from firecrawl import Firecrawl
from dotenv import load_dotenv

from rag import initialize_rag_pipeline
import os


load_dotenv()

# Create a FastMCP server
mcp = FastMCP("mcp-rag")



# Initialize the RAG pipeline
rag_pipeline = initialize_rag_pipeline()

# TOOLS

@mcp.tool()
def ml_faq_retrieval(query: str) -> str:
    """
    Retrieves the most relevant documents from the ml-faq-collection.
    Use this tool when the user asks a question about machine learning.

    Input:
        query: str -> User query to retrieve the most relevant documents from the ml-faq-collection.
    
    Output:
        response: str -> Most relevant documents from the collection.
    """
    if not isinstance(query, str):
        raise ValueError("Query must be a string")
    
    results = rag_pipeline.query(query)
    
    # Check if we have results
    if not results.get('documents') or not results['documents'][0]:
        return "No relevant information found in the knowledge base."
    
    # Select the top 3 results
    documents = results['documents'][0][:3]
    
    # Create combined prompt similar to QDrantVDB example
    combined_prompt = []
    
    for doc in documents:
        # Each document contains the full Q&A pair
        context = doc.strip()
        combined_prompt.append(context)
    
    # Join with separator like in the QDrantVDB example
    final_output = "\n\n---\n\n".join(combined_prompt)
    return final_output
    


@mcp.tool()
def firecrawl_web_search(query: str) -> list[str]:
    """
    Search for information on a given topic using Firecrawl.
    Use this tool when the user asks a specific question that is not related to general machine learning.

    Input:
        query: str -> User query to search for information.
    
    Output:
        context: list[str] -> List of most relevant web search results.
    """
    if not isinstance(query, str):
        raise ValueError("Query must be a string")


    firecrawl = Firecrawl(api_key=os.getenv("FIRECRAWL_API_KEY"))

    results = firecrawl.search(
        query=query,
        limit=3,
    )
    # Extract web results and format them as strings
    web_results = []
    if results.web:
        for result in results.web:
            # Format each result as a readable string
            formatted_result = f"Title: {result.title}\nURL: {result.url}\nDescription: {result.description}"
            web_results.append(formatted_result)

    return web_results


if __name__ == "__main__":
    mcp.run()








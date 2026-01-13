import re
import os
from typing import List, Dict, Any, Optional
import chromadb
from loguru import logger
from dotenv import load_dotenv 

load_dotenv()

# Import faq_text from file
with open('faq_text.txt', 'r', encoding='utf-8') as file:
    faq_text = file.read()


class DocumentProcessor:
    """Handles document processing and text extraction."""
    
    def __init__(self):
        self.logger = logger
    
    def load_faq_from_file(self, file_path: str) -> str:
        """Load FAQ text from a file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            self.logger.info(f"Successfully loaded FAQ from {file_path}")
            return content
        except FileNotFoundError:
            self.logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            self.logger.error(f"Error loading file {file_path}: {str(e)}")
            raise
    
    def parse_faq_text(self) -> List[str]:
        """Parse FAQ text into individual Question/Answer pairs."""
        try:
            # Split the faq_text into individual Question/Answer pairs
            faq_list = re.findall(
                r"(Question \d+:.+?Answer \d+:.+?)(?=Question \d+:|$)", 
                faq_text, 
                re.DOTALL
            )
            
            # Clean up the documents
            documents = [faq.strip() for faq in faq_list]
            
            self.logger.info(f"Parsed {len(documents)} FAQ documents")
            return documents
        except Exception as e:
            self.logger.error(f"Error parsing FAQ text: {str(e)}")
            raise
    
    def create_document_ids(self, documents: List[str]) -> List[str]:
        """Create unique IDs for documents."""
        return [f"faq_{i+1}" for i in range(len(documents))]


class CloudVectorStore:
    """Handles cloud-based vector database operations using ChromaDB Cloud."""
    
    def __init__(self):
        self.api_key = os.getenv("CHROMA_API_KEY")
        self.tenant = os.getenv("CHROMA_TENANT")
        self.database = os.getenv("CHROMA_DATABASE")
        self.client = None
        self.collection = None
        self.logger = logger
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize ChromaDB Cloud client."""
        try:
            self.client = chromadb.CloudClient(
                api_key=self.api_key,
                tenant=self.tenant,
                database=self.database
            )
            self.logger.info(f"ChromaDB Cloud client initialized for database: {self.database}")
        except Exception as e:
            self.logger.error(f"Error initializing ChromaDB Cloud client: {str(e)}")
            raise
    
    def get_or_create_collection(self, collection_name: str):
        """Get or create a collection."""
        try:
            self.collection = self.client.get_or_create_collection(collection_name)
            self.logger.info(f"Retrieved/created collection: {collection_name}")
            return self.collection
        except Exception as e:
            self.logger.error(f"Error getting/creating collection: {str(e)}")
            raise
    
    def add_documents(self, documents: List[str], ids: List[str]) -> None:
        """Add documents to the collection."""
        try:
            if not self.collection:
                raise ValueError("Collection not initialized. Call get_or_create_collection() first.")
            
            self.collection.add(
                documents=documents,
                ids=ids
            )
            self.logger.info(f"Added {len(documents)} documents to collection")
        except Exception as e:
            self.logger.error(f"Error adding documents: {str(e)}")
            raise
    
    def query_documents(self, query_texts: List[str]) -> Dict[str, Any]:
        """Query documents from the collection."""
        try:
            if not self.collection:
                raise ValueError("Collection not initialized. Call get_or_create_collection() first.")
            
            results = self.collection.query(
                query_texts=query_texts
            )
            
            self.logger.info(f"Query returned {len(results.get('ids', [[]])[0])} results")
            return results
        except Exception as e:
            self.logger.error(f"Error querying documents: {str(e)}")
            raise


class RAGPipeline:
    """Main RAG pipeline that orchestrates document processing and cloud vector operations."""
    
    def __init__(self):
        self.document_processor = DocumentProcessor()
        self.vector_store = CloudVectorStore()
        self.logger = logger
        self.is_initialized = False
    
    def initialize(self, collection_name: str = "ml-faq-collection") -> None:
        """Initialize the RAG pipeline with FAQ data."""
        try:
            # Parse FAQ text
            documents = self.document_processor.parse_faq_text()
            ids = self.document_processor.create_document_ids(documents)
            
            # Initialize cloud vector store
            self.vector_store.get_or_create_collection(collection_name)
            
            # Add documents to collection
            self.vector_store.add_documents(documents, ids)
            
            self.is_initialized = True
            self.logger.info("RAG pipeline initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error initializing RAG pipeline: {str(e)}")
            raise
    
    def query(self, question: str) -> Dict[str, Any]:
        """Query the RAG pipeline with a question."""
        try:
            if not self.is_initialized:
                raise ValueError("RAG pipeline not initialized. Call initialize() first.")
            
            # Query the vector store
            results = self.vector_store.query_documents([question])
            
            self.logger.info(f"Query processed successfully for: {question}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error processing query: {str(e)}")
            raise


# Convenience functions for easy usage
def create_rag_pipeline() -> RAGPipeline:
    """Create and return a new RAG pipeline instance."""
    return RAGPipeline()


def initialize_rag_pipeline(collection_name: str = "ml-faq-collection") -> RAGPipeline:
    """Create, initialize, and return a RAG pipeline."""
    pipeline = create_rag_pipeline()
    pipeline.initialize(collection_name)
    return pipeline
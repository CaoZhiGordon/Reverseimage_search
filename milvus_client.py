"""
Milvus client for managing vector database operations
"""

from typing import List, Optional, Tuple, Any
from pymilvus import (
    connections, utility, FieldSchema, CollectionSchema, 
    DataType, Collection
)
from config import (
    COLLECTION_NAME, DIMENSION, MILVUS_HOST, MILVUS_PORT, MILVUS_URI,
    INDEX_TYPE, METRIC_TYPE, NLIST, SEARCH_NPROBE, TOP_K
)


class MilvusClient:
    """Client for managing Milvus vector database operations"""
    
    def __init__(self, 
                 host: str = MILVUS_HOST, 
                 port: str = MILVUS_PORT,
                 collection_name: str = COLLECTION_NAME):
        """
        Initialize Milvus client
        
        Args:
            host: Milvus server host
            port: Milvus server port
            collection_name: Name of the collection to use
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.collection = None
        
    def connect(self) -> None:
        """Connect to Milvus instance"""
        # Try to connect to Milvus Lite first (using newer pymilvus API)
        try:
            # For newer pymilvus versions, use MilvusClient directly
            from pymilvus import MilvusClient as MLClient
            self._lite_client = MLClient(uri=MILVUS_URI)
            connections.connect(alias="default", uri=MILVUS_URI)
            print(f"Connected to Milvus Lite at {MILVUS_URI}")
            return
        except Exception as e:
            print(f"Failed to connect to Milvus Lite: {e}")
            print("Trying to connect to Milvus server...")
        
        # Fall back to server connection
        try:
            connections.connect(host=self.host, port=self.port)
            print(f"Connected to Milvus server at {self.host}:{self.port}")
        except Exception as e:
            print(f"Failed to connect to Milvus server: {e}")
            raise Exception(f"Failed to connect to both Milvus Lite and server. "
                          f"Please make sure Milvus is running or check the configuration.")
    
    def disconnect(self) -> None:
        """Disconnect from Milvus instance"""
        try:
            connections.disconnect("default")
            print("Disconnected from Milvus")
        except Exception as e:
            print(f"Error disconnecting from Milvus: {e}")
    
    def drop_collection_if_exists(self) -> None:
        """Drop the collection if it already exists"""
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            print(f"Dropped existing collection: {self.collection_name}")
    
    def create_collection(self, dimension: int = DIMENSION) -> Collection:
        """
        Create a new collection for image search
        
        Args:
            dimension: Dimension of the embedding vectors
            
        Returns:
            Created collection object
        """
        # Define fields for the collection
        fields = [
            FieldSchema(
                name='id', 
                dtype=DataType.INT64, 
                is_primary=True, 
                auto_id=True,
                description="Primary key"
            ),
            FieldSchema(
                name='filepath', 
                dtype=DataType.VARCHAR, 
                max_length=500,  # Increased from 200 to handle longer paths
                description="Path to the image file"
            ),
            FieldSchema(
                name='image_embedding', 
                dtype=DataType.FLOAT_VECTOR, 
                dim=dimension,
                description="Image embedding vector"
            )
        ]
        
        # Create schema
        schema = CollectionSchema(
            fields=fields, 
            description="Image search collection"
        )
        
        # Create collection
        self.collection = Collection(
            name=self.collection_name, 
            schema=schema
        )
        
        print(f"Created collection: {self.collection_name}")
        return self.collection
    
    def create_index(self, 
                    field_name: str = "image_embedding",
                    index_type: str = INDEX_TYPE,
                    metric_type: str = METRIC_TYPE,
                    nlist: int = NLIST) -> None:
        """
        Create index for the collection
        
        Args:
            field_name: Name of the field to index
            index_type: Type of index to create
            metric_type: Distance metric to use
            nlist: Number of cluster units
        """
        if self.collection is None:
            raise ValueError("Collection not created. Call create_collection first.")
        
        index_params = {
            'metric_type': metric_type,
            'index_type': index_type,
            'params': {'nlist': nlist}
        }
        
        self.collection.create_index(
            field_name=field_name, 
            index_params=index_params
        )
        print(f"Created index for field: {field_name}")
    
    def load_collection(self) -> None:
        """Load collection into memory"""
        if self.collection is None:
            raise ValueError("Collection not created. Call create_collection first.")
        
        self.collection.load()
        print(f"Loaded collection: {self.collection_name} into memory")
    
    def get_collection(self) -> Collection:
        """
        Get existing collection or create new one
        
        Returns:
            Collection object
        """
        if self.collection is None:
            if utility.has_collection(self.collection_name):
                self.collection = Collection(self.collection_name)
                print(f"Retrieved existing collection: {self.collection_name}")
            else:
                self.create_collection()
                self.create_index()
                self.load_collection()
        
        return self.collection
    
    def insert_data(self, filepaths: List[str], embeddings: List[List[float]]) -> None:
        """
        Insert image data into the collection
        
        Args:
            filepaths: List of image file paths
            embeddings: List of embedding vectors
        """
        if self.collection is None:
            raise ValueError("Collection not created. Call get_collection first.")
        
        if len(filepaths) != len(embeddings):
            raise ValueError("Number of filepaths must match number of embeddings")
        
        # Insert data
        self.collection.insert([filepaths, embeddings])
        print(f"Inserted {len(filepaths)} records into collection")
    
    def flush_collection(self) -> None:
        """Flush collection to ensure data is persisted"""
        if self.collection is None:
            raise ValueError("Collection not created. Call get_collection first.")
        
        self.collection.flush()
        print("Flushed collection data")
    
    def search(self, 
               query_embeddings: List[List[float]], 
               limit: int = TOP_K,
               nprobe: int = SEARCH_NPROBE,
               output_fields: Optional[List[str]] = None) -> Any:
        """
        Search for similar images
        
        Args:
            query_embeddings: List of query embedding vectors
            limit: Number of results to return
            nprobe: Number of clusters to search
            output_fields: Fields to include in results
            
        Returns:
            Search results
        """
        if self.collection is None:
            raise ValueError("Collection not created. Call get_collection first.")
        
        if output_fields is None:
            output_fields = ['filepath']
        
        search_params = {'nprobe': nprobe}
        
        results = self.collection.search(
            query_embeddings,
            anns_field='image_embedding',
            param=search_params,
            limit=limit,
            output_fields=output_fields
        )
        
        return results
    
    def get_collection_stats(self) -> dict:
        """
        Get collection statistics
        
        Returns:
            Dictionary containing collection statistics
        """
        if self.collection is None:
            return {"error": "Collection not initialized"}
        
        try:
            stats = {
                "name": self.collection.name,
                "num_entities": self.collection.num_entities,
                "description": self.collection.description
            }
            return stats
        except Exception as e:
            return {"error": str(e)}
    
    def setup_collection(self, drop_existing: bool = True) -> Collection:
        """
        Complete setup of collection (drop, create, index, load)
        
        Args:
            drop_existing: Whether to drop existing collection
            
        Returns:
            Collection object
        """
        if drop_existing:
            self.drop_collection_if_exists()
        
        self.create_collection()
        self.create_index()
        self.load_collection()
        
        return self.collection
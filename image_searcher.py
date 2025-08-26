"""
Image searcher for finding similar images using Milvus
"""

from typing import List, Tuple, Optional, Union
import time
from PIL import Image

from milvus_client import MilvusClient
from feature_extractor import ImageFeatureExtractor
from config import TOP_K, SEARCH_NPROBE


class SearchResult:
    """Container for search result"""
    
    def __init__(self, filepath: str, distance: float, score: float = None):
        self.filepath = filepath
        self.distance = distance
        self.score = score if score is not None else 1.0 / (1.0 + distance)
    
    def __repr__(self):
        return f"SearchResult(filepath='{self.filepath}', distance={self.distance:.4f}, score={self.score:.4f})"


class ImageSearcher:
    """Handle searching for similar images in Milvus vector database"""
    
    def __init__(self,
                 milvus_client: Optional[MilvusClient] = None,
                 feature_extractor: Optional[ImageFeatureExtractor] = None):
        """
        Initialize the image searcher
        
        Args:
            milvus_client: Milvus client instance
            feature_extractor: Feature extractor instance
        """
        self.milvus_client = milvus_client or MilvusClient()
        self.feature_extractor = feature_extractor or ImageFeatureExtractor()
        
        # Connect to Milvus and get collection
        self.milvus_client.connect()
        self.collection = self.milvus_client.get_collection()
        
        print("ImageSearcher initialized successfully")
    
    def search_by_image_path(self, 
                           query_image_path: str,
                           top_k: int = TOP_K,
                           nprobe: int = SEARCH_NPROBE) -> Tuple[List[SearchResult], float]:
        """
        Search for similar images using an image file path
        
        Args:
            query_image_path: Path to the query image
            top_k: Number of similar images to return
            nprobe: Number of clusters to search
            
        Returns:
            Tuple of (search_results, search_time)
        """
        return self.search_by_images([query_image_path], top_k, nprobe)
    
    def search_by_image(self,
                       query_image: Image.Image,
                       top_k: int = TOP_K,
                       nprobe: int = SEARCH_NPROBE) -> Tuple[List[SearchResult], float]:
        """
        Search for similar images using a PIL Image
        
        Args:
            query_image: PIL Image object
            top_k: Number of similar images to return
            nprobe: Number of clusters to search
            
        Returns:
            Tuple of (search_results, search_time)
        """
        # Extract features from the image
        start_time = time.time()
        features = self.feature_extractor.extract_single_feature(query_image)
        
        # Perform search
        results = self.milvus_client.search(
            query_embeddings=[features],
            limit=top_k,
            nprobe=nprobe,
            output_fields=['filepath']
        )
        
        search_time = time.time() - start_time
        
        # Convert results to SearchResult objects
        search_results = []
        if results and len(results) > 0:
            for hit in results[0]:  # results[0] because we have only one query
                result = SearchResult(
                    filepath=hit.entity.get('filepath'),
                    distance=hit.distance
                )
                search_results.append(result)
        
        return search_results, search_time
    
    def search_by_images(self,
                        query_image_paths: List[str],
                        top_k: int = TOP_K,
                        nprobe: int = SEARCH_NPROBE) -> Tuple[List[List[SearchResult]], float]:
        """
        Search for similar images using multiple query images (batch search)
        
        Args:
            query_image_paths: List of paths to query images
            top_k: Number of similar images to return for each query
            nprobe: Number of clusters to search
            
        Returns:
            Tuple of (list_of_search_results, search_time)
        """
        if not query_image_paths:
            return [], 0.0
        
        start_time = time.time()
        
        try:
            # Extract features for all query images
            all_features = []
            for path in query_image_paths:
                features = self.feature_extractor.extract_single_feature(path)
                all_features.append(features)
            
            # Perform batch search
            results = self.milvus_client.search(
                query_embeddings=all_features,
                limit=top_k,
                nprobe=nprobe,
                output_fields=['filepath']
            )
            
            search_time = time.time() - start_time
            
            # Convert results to SearchResult objects
            all_search_results = []
            for query_results in results:
                query_search_results = []
                for hit in query_results:
                    result = SearchResult(
                        filepath=hit.entity.get('filepath'),
                        distance=hit.distance
                    )
                    query_search_results.append(result)
                all_search_results.append(query_search_results)
            
            return all_search_results, search_time
            
        except Exception as e:
            print(f"Error during search: {e}")
            return [[] for _ in query_image_paths], 0.0
    
    def search_by_features(self,
                          query_features: List[List[float]],
                          top_k: int = TOP_K,
                          nprobe: int = SEARCH_NPROBE) -> Tuple[List[List[SearchResult]], float]:
        """
        Search for similar images using pre-computed feature vectors
        
        Args:
            query_features: List of feature vectors
            top_k: Number of similar images to return for each query
            nprobe: Number of clusters to search
            
        Returns:
            Tuple of (list_of_search_results, search_time)
        """
        start_time = time.time()
        
        try:
            # Perform search
            results = self.milvus_client.search(
                query_embeddings=query_features,
                limit=top_k,
                nprobe=nprobe,
                output_fields=['filepath']
            )
            
            search_time = time.time() - start_time
            
            # Convert results to SearchResult objects
            all_search_results = []
            for query_results in results:
                query_search_results = []
                for hit in query_results:
                    result = SearchResult(
                        filepath=hit.entity.get('filepath'),
                        distance=hit.distance
                    )
                    query_search_results.append(result)
                all_search_results.append(query_search_results)
            
            return all_search_results, search_time
            
        except Exception as e:
            print(f"Error during search: {e}")
            return [[] for _ in query_features], 0.0
    
    def get_similar_images(self,
                          query_image_path: str,
                          top_k: int = TOP_K,
                          min_score: float = 0.0) -> List[SearchResult]:
        """
        Get similar images with optional score filtering
        
        Args:
            query_image_path: Path to the query image
            top_k: Number of similar images to return
            min_score: Minimum similarity score (0-1)
            
        Returns:
            List of SearchResult objects
        """
        results, _ = self.search_by_image_path(query_image_path, top_k)
        
        # Filter by minimum score if specified
        if min_score > 0:
            results = [r for r in results if r.score >= min_score]
        
        return results
    
    def get_search_stats(self) -> dict:
        """
        Get statistics about the search collection
        
        Returns:
            Dictionary containing search statistics
        """
        stats = self.milvus_client.get_collection_stats()
        
        # Add feature extractor info
        model_info = self.feature_extractor.get_model_info()
        stats.update({
            "model_info": model_info,
            "search_config": {
                "default_top_k": TOP_K,
                "default_nprobe": SEARCH_NPROBE
            }
        })
        
        return stats
    
    def close(self):
        """Close connections and cleanup"""
        try:
            self.milvus_client.disconnect()
            print("ImageSearcher closed successfully")
        except Exception as e:
            print(f"Error closing ImageSearcher: {e}")


def search_similar_images(query_image_paths: List[str],
                         top_k: int = TOP_K,
                         milvus_host: str = None,
                         milvus_port: str = None) -> Tuple[List[List[SearchResult]], float]:
    """
    Convenience function to search for similar images
    
    Args:
        query_image_paths: List of query image paths
        top_k: Number of results to return per query
        milvus_host: Milvus host (optional)
        milvus_port: Milvus port (optional)
        
    Returns:
        Tuple of (search_results, search_time)
    """
    # Create clients
    milvus_client = MilvusClient()
    if milvus_host:
        milvus_client.host = milvus_host
    if milvus_port:
        milvus_client.port = milvus_port
    
    feature_extractor = ImageFeatureExtractor()
    
    # Create searcher and perform search
    searcher = ImageSearcher(
        milvus_client=milvus_client,
        feature_extractor=feature_extractor
    )
    
    try:
        results, search_time = searcher.search_by_images(query_image_paths, top_k)
        return results, search_time
    finally:
        searcher.close()
"""
Image indexer for inserting image embeddings into Milvus
"""

from typing import List, Tuple, Optional
from tqdm import tqdm
import time

from milvus_client import MilvusClient
from feature_extractor import ImageFeatureExtractor
from data_utils import validate_image_paths
from config import BATCH_SIZE


class ImageIndexer:
    """Handle indexing of images into Milvus vector database"""
    
    def __init__(self, 
                 milvus_client: Optional[MilvusClient] = None,
                 feature_extractor: Optional[ImageFeatureExtractor] = None,
                 batch_size: int = BATCH_SIZE):
        """
        Initialize the image indexer
        
        Args:
            milvus_client: Milvus client instance
            feature_extractor: Feature extractor instance
            batch_size: Batch size for processing images
        """
        self.milvus_client = milvus_client or MilvusClient()
        self.feature_extractor = feature_extractor or ImageFeatureExtractor()
        self.batch_size = batch_size
        
        # Connect to Milvus and setup collection
        self.milvus_client.connect()
        self.milvus_client.setup_collection(drop_existing=True)
        
        print(f"ImageIndexer initialized with batch size: {batch_size}")
    
    def index_images(self, image_paths: List[str]) -> Tuple[int, int]:
        """
        Index a list of images into Milvus
        
        Args:
            image_paths: List of paths to image files
            
        Returns:
            Tuple of (successful_count, total_count)
        """
        # Validate image paths
        valid_paths = validate_image_paths(image_paths)
        
        if not valid_paths:
            print("No valid image paths found")
            return 0, len(image_paths)
        
        print(f"Starting to index {len(valid_paths)} images...")
        
        successful_count = 0
        data_batch = [[], []]  # [processed_images, filepaths]
        
        # Process images in batches with progress bar
        with tqdm(total=len(valid_paths), desc="Indexing images") as pbar:
            for i, path in enumerate(valid_paths):
                try:
                    # Preprocess image
                    processed_img = self.feature_extractor.preprocess_image(path)
                    data_batch[0].append(processed_img)
                    data_batch[1].append(path)
                    
                    # Process batch when full or at end
                    if len(data_batch[0]) >= self.batch_size or i == len(valid_paths) - 1:
                        batch_success = self._process_batch(data_batch)
                        successful_count += batch_success
                        
                        # Reset batch
                        data_batch = [[], []]
                    
                    pbar.update(1)
                    
                except Exception as e:
                    print(f"Error processing image {path}: {e}")
                    pbar.update(1)
                    continue
        
        # Flush collection to ensure all data is persisted
        self.milvus_client.flush_collection()
        
        print(f"Indexing completed: {successful_count}/{len(valid_paths)} images successfully indexed")
        return successful_count, len(valid_paths)
    
    def _process_batch(self, data_batch: List[List]) -> int:
        """
        Process a batch of images and insert into Milvus
        
        Args:
            data_batch: Batch containing [processed_images, filepaths]
            
        Returns:
            Number of successfully processed images in this batch
        """
        if not data_batch[0]:  # Empty batch
            return 0
        
        try:
            # Extract features for the batch
            features = self.feature_extractor.extract_features(data_batch[0])
            
            # Convert to list format expected by Milvus
            feature_lists = features.tolist()
            
            # Insert into Milvus
            self.milvus_client.insert_data(data_batch[1], feature_lists)
            
            return len(data_batch[0])
            
        except Exception as e:
            print(f"Error processing batch: {e}")
            return 0
    
    def index_single_image(self, image_path: str) -> bool:
        """
        Index a single image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Validate path
            if not validate_image_paths([image_path]):
                return False
            
            # Extract features
            features = self.feature_extractor.extract_single_feature(image_path)
            
            # Insert into Milvus
            self.milvus_client.insert_data([image_path], [features])
            self.milvus_client.flush_collection()
            
            print(f"Successfully indexed image: {image_path}")
            return True
            
        except Exception as e:
            print(f"Error indexing image {image_path}: {e}")
            return False
    
    def get_indexing_stats(self) -> dict:
        """
        Get statistics about the indexed data
        
        Returns:
            Dictionary containing indexing statistics
        """
        stats = self.milvus_client.get_collection_stats()
        
        # Add feature extractor info
        model_info = self.feature_extractor.get_model_info()
        stats.update({
            "model_info": model_info,
            "batch_size": self.batch_size
        })
        
        return stats
    
    def close(self):
        """Close connections and cleanup"""
        try:
            self.milvus_client.disconnect()
            print("ImageIndexer closed successfully")
        except Exception as e:
            print(f"Error closing ImageIndexer: {e}")


def index_dataset(image_paths: List[str], 
                 batch_size: int = BATCH_SIZE,
                 milvus_host: str = None,
                 milvus_port: str = None) -> Tuple[int, int]:
    """
    Convenience function to index a dataset
    
    Args:
        image_paths: List of image file paths
        batch_size: Batch size for processing
        milvus_host: Milvus host (optional)
        milvus_port: Milvus port (optional)
        
    Returns:
        Tuple of (successful_count, total_count)
    """
    # Create clients
    milvus_client = MilvusClient()
    if milvus_host:
        milvus_client.host = milvus_host
    if milvus_port:
        milvus_client.port = milvus_port
    
    feature_extractor = ImageFeatureExtractor()
    
    # Create indexer and index images
    indexer = ImageIndexer(
        milvus_client=milvus_client,
        feature_extractor=feature_extractor,
        batch_size=batch_size
    )
    
    try:
        result = indexer.index_images(image_paths)
        return result
    finally:
        indexer.close()
"""
Main script for Image Search with PyTorch and Milvus
"""

import os
import argparse
import time
from typing import List, Optional

from data_utils import setup_default_dataset, setup_custom_dataset, get_image_paths
from image_indexer import ImageIndexer
from image_searcher import ImageSearcher
from visualizer import visualize_search
from config import DEFAULT_SEARCH_PATH, TOP_K


def index_images(data_dir: str, use_default_dataset: bool = False) -> None:
    """
    Index images into Milvus
    
    Args:
        data_dir: Directory containing images to index
        use_default_dataset: Whether to use the default dataset
    """
    print("=" * 60)
    print("INDEXING IMAGES")
    print("=" * 60)
    
    # Get image paths
    if use_default_dataset:
        print("Setting up default dataset...")
        image_paths = setup_default_dataset()
    else:
        print(f"Setting up custom dataset from: {data_dir}")
        image_paths = setup_custom_dataset(data_dir)
    
    if not image_paths:
        print("No images found to index!")
        return
    
    print(f"Found {len(image_paths)} images to index")
    
    # Create indexer and index images
    indexer = ImageIndexer()
    
    try:
        start_time = time.time()
        successful_count, total_count = indexer.index_images(image_paths)
        end_time = time.time()
        
        print(f"\\nIndexing completed in {end_time - start_time:.2f} seconds")
        print(f"Successfully indexed: {successful_count}/{total_count} images")
        
        # Print statistics
        stats = indexer.get_indexing_stats()
        print(f"\\nCollection Statistics:")
        print(f"- Name: {stats.get('name', 'N/A')}")
        print(f"- Total entities: {stats.get('num_entities', 'N/A')}")
        print(f"- Model: {stats.get('model_info', {}).get('model_name', 'N/A')}")
        print(f"- Feature dimension: {stats.get('model_info', {}).get('feature_dimension', 'N/A')}")
        
    finally:
        indexer.close()


def search_images(query_dir: str, top_k: int = TOP_K, save_results: bool = True) -> None:
    """
    Search for similar images
    
    Args:
        query_dir: Directory containing query images
        top_k: Number of similar images to return
        save_results: Whether to save visualization results
    """
    print("=" * 60)
    print("SEARCHING IMAGES")
    print("=" * 60)
    
    # Get query image paths
    if not os.path.exists(query_dir):
        print(f"Query directory does not exist: {query_dir}")
        return
    
    query_paths = get_image_paths(query_dir, recursive=True)
    
    if not query_paths:
        print(f"No images found in query directory: {query_dir}")
        return
    
    print(f"Found {len(query_paths)} query images")
    
    # Create searcher and perform search
    searcher = ImageSearcher()
    
    try:
        print(f"Searching for top {top_k} similar images...")
        search_results, search_time = searcher.search_by_images(query_paths, top_k)
        
        print(f"\\nSearch completed in {search_time:.4f} seconds")
        
        # Print results
        for i, (query_path, results) in enumerate(zip(query_paths, search_results)):
            print(f"\\nQuery {i+1}: {os.path.basename(query_path)}")
            for j, result in enumerate(results):
                print(f"  {j+1}. {os.path.basename(result.filepath)} "
                      f"(distance: {result.distance:.4f}, score: {result.score:.4f})")
        
        # Visualize results
        if save_results:
            save_path = 'search_result.png'
            print(f"\\nSaving visualization to: {save_path}")
            visualize_search(query_paths, search_results, search_time, save_path)
        
        # Print search statistics
        stats = searcher.get_search_stats()
        print(f"\\nSearch Statistics:")
        print(f"- Collection entities: {stats.get('num_entities', 'N/A')}")
        print(f"- Model: {stats.get('model_info', {}).get('model_name', 'N/A')}")
        print(f"- Search time: {search_time:.4f} seconds")
        print(f"- Average time per query: {search_time/len(query_paths):.4f} seconds")
        
    finally:
        searcher.close()


def demo_with_default_dataset() -> None:
    """
    Run a complete demo with the default dataset
    """
    print("=" * 60)
    print("RUNNING DEMO WITH DEFAULT DATASET")
    print("=" * 60)
    
    # Step 1: Index the default dataset
    index_images("", use_default_dataset=True)
    
    # Step 2: Search with test images
    test_dir = "./paintings/test_paintings"
    if os.path.exists(test_dir):
        search_images(test_dir)
    else:
        print(f"\\nTest directory not found: {test_dir}")
        print("Please create a test_images directory with some query images")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Image Search with PyTorch and Milvus')
    parser.add_argument('--mode', choices=['index', 'search', 'demo'], required=True,
                       help='Mode to run: index, search, or demo')
    parser.add_argument('--data_dir', type=str,
                       help='Directory containing images to index')
    parser.add_argument('--query_dir', type=str, default=DEFAULT_SEARCH_PATH,
                       help='Directory containing query images for search')
    parser.add_argument('--top_k', type=int, default=TOP_K,
                       help='Number of similar images to return')
    parser.add_argument('--use_default_dataset', action='store_true',
                       help='Use default dataset for indexing')
    parser.add_argument('--no_save', action='store_true',
                       help='Do not save visualization results')
    
    args = parser.parse_args()
    
    if args.mode == 'index':
        if not args.data_dir and not args.use_default_dataset:
            print("Error: --data_dir is required for indexing mode (or use --use_default_dataset)")
            return
        
        index_images(args.data_dir or "", args.use_default_dataset)
    
    elif args.mode == 'search':
        search_images(args.query_dir, args.top_k, not args.no_save)
    
    elif args.mode == 'demo':
        demo_with_default_dataset()
    
    print("\\nDone!")


if __name__ == "__main__":
    main()
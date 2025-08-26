"""
Data utilities for downloading and processing image datasets
"""

import os
import glob
import zipfile
from typing import List, Optional
import gdown
from config import (
    DEFAULT_DATASET_URL, DEFAULT_OUTPUT_PATH, DEFAULT_EXTRACT_PATH,
    SUPPORTED_EXTENSIONS
)


def download_default_dataset(url: str = DEFAULT_DATASET_URL, 
                            output_path: str = DEFAULT_OUTPUT_PATH) -> str:
    """
    Download the default dataset from Google Drive
    
    Args:
        url: Google Drive URL for the dataset
        output_path: Local path to save the downloaded file
        
    Returns:
        Path to the downloaded file
    """
    print(f"Downloading dataset from {url}...")
    print("Note: Dataset size is 2.35 GB, download time depends on network conditions.")
    
    gdown.download(url, output_path, quiet=False)
    print(f"Dataset downloaded to {output_path}")
    
    return output_path


def extract_dataset(zip_path: str, extract_path: str = DEFAULT_EXTRACT_PATH) -> str:
    """
    Extract the downloaded dataset
    
    Args:
        zip_path: Path to the zip file
        extract_path: Directory to extract files to
        
    Returns:
        Path to the extracted directory
    """
    print(f"Extracting dataset from {zip_path} to {extract_path}...")
    
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_path)
    
    print(f"Dataset extracted to {extract_path}")
    return extract_path


def get_image_paths(data_dir: str, recursive: bool = True) -> List[str]:
    """
    Get all image file paths from a directory
    
    Args:
        data_dir: Directory containing images
        recursive: Whether to search recursively in subdirectories
        
    Returns:
        List of image file paths
    """
    image_paths = []
    
    if recursive:
        # Search recursively for all supported image formats
        for ext in SUPPORTED_EXTENSIONS:
            pattern = os.path.join(data_dir, '**', f'*{ext}')
            image_paths.extend(glob.glob(pattern, recursive=True))
            # Also search for uppercase extensions
            pattern = os.path.join(data_dir, '**', f'*{ext.upper()}')
            image_paths.extend(glob.glob(pattern, recursive=True))
    else:
        # Search only in the specified directory
        for ext in SUPPORTED_EXTENSIONS:
            pattern = os.path.join(data_dir, f'*{ext}')
            image_paths.extend(glob.glob(pattern))
            # Also search for uppercase extensions
            pattern = os.path.join(data_dir, f'*{ext.upper()}')
            image_paths.extend(glob.glob(pattern))
    
    print(f"Found {len(image_paths)} images in {data_dir}")
    return image_paths


def setup_default_dataset() -> List[str]:
    """
    Download and setup the default dataset
    
    Returns:
        List of image file paths
    """
    # Download dataset if not exists
    if not os.path.exists(DEFAULT_OUTPUT_PATH):
        download_default_dataset()
    
    # Extract dataset if not exists
    if not os.path.exists(DEFAULT_EXTRACT_PATH):
        extract_dataset(DEFAULT_OUTPUT_PATH)
    
    # Get image paths
    # The default dataset has images in paintings/paintings/ subdirectory
    paintings_dir = os.path.join(DEFAULT_EXTRACT_PATH, 'paintings')
    if os.path.exists(paintings_dir):
        return get_image_paths(paintings_dir, recursive=True)
    else:
        return get_image_paths(DEFAULT_EXTRACT_PATH, recursive=True)


def setup_custom_dataset(data_dir: str) -> List[str]:
    """
    Setup a custom dataset from a local directory
    
    Args:
        data_dir: Path to the directory containing images
        
    Returns:
        List of image file paths
    """
    if not os.path.exists(data_dir):
        raise ValueError(f"Data directory does not exist: {data_dir}")
    
    return get_image_paths(data_dir, recursive=True)


def validate_image_paths(image_paths: List[str]) -> List[str]:
    """
    Validate that all image paths exist and are readable
    
    Args:
        image_paths: List of image file paths
        
    Returns:
        List of valid image file paths
    """
    valid_paths = []
    
    for path in image_paths:
        if os.path.exists(path) and os.path.isfile(path):
            valid_paths.append(path)
        else:
            print(f"Warning: Invalid image path: {path}")
    
    print(f"Validated {len(valid_paths)} out of {len(image_paths)} image paths")
    return valid_paths
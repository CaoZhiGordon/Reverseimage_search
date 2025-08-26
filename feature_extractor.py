"""
Feature extractor using DINOv2 and PyTorch ResNet50 for image embeddings
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from typing import List, Union, Tuple
import numpy as np
from config import MODEL_NAME, MODEL_WEIGHTS, IMAGE_SIZE, RESIZE_SIZE

# DINOv2 support
try:
    from transformers import AutoImageProcessor, AutoModel
    DINOV2_AVAILABLE = True
except ImportError:
    print("Warning: transformers not available. DINOv2 support disabled.")
    DINOV2_AVAILABLE = False


class ImageFeatureExtractor:
    """Extract features from images using DINOv2 or ResNet50"""
    
    def __init__(self, 
                 model_name: str = MODEL_NAME,
                 weights: str = MODEL_WEIGHTS,
                 device: str = None):
        """
        Initialize the feature extractor
        
        Args:
            model_name: Name of the model to use
            weights: Pre-trained weights to use
            device: Device to run the model on ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.weights = weights
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load and prepare model
        self.model = self._load_model()
        self.preprocess = self._get_preprocessing()
        
    def _load_model(self):
        """
        Load and prepare the model (DINOv2 or ResNet50)
        
        Returns:
            Model for feature extraction
        """
        try:
            if self.model_name.lower() == 'dinov2':
                if not DINOV2_AVAILABLE:
                    raise ImportError("transformers library is required for DINOv2. Please install it: pip install transformers")
                
                # Load DINOv2 model
                print(f"Loading DINOv2 model: {self.weights}")
                self.processor = AutoImageProcessor.from_pretrained(self.weights)
                model = AutoModel.from_pretrained(self.weights)
                model = model.to(self.device)
                model.eval()
                
                print(f"Loaded DINOv2 model successfully")
                return model
                
            elif self.model_name.lower() == 'resnet50':
                # Load pre-trained ResNet50
                model = torch.hub.load(
                    'pytorch/vision:v0.10.0', 
                    'resnet50', 
                    pretrained=True
                )
                # Remove the final classification layer to get features
                # ResNet50 outputs 2048-dimensional features before the final FC layer
                model = nn.Sequential(*(list(model.children())[:-1]))
                model = model.to(self.device)
                model.eval()
                
                print(f"Loaded ResNet50 model successfully")
                return model
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def _get_preprocessing(self):
        """
        Get preprocessing transforms for images
        
        Returns:
            Composed transforms for image preprocessing or None for DINOv2
        """
        if self.model_name.lower() == 'dinov2':
            # DINOv2 uses its own processor, no need for custom preprocessing
            return None
        else:
            # Traditional preprocessing for ResNet50
            return transforms.Compose([
                transforms.Resize(RESIZE_SIZE),
                transforms.CenterCrop(IMAGE_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet means
                    std=[0.229, 0.224, 0.225]   # ImageNet stds
                ),
            ])
    
    def preprocess_image(self, image: Union[str, Image.Image]):
        """
        Preprocess a single image
        
        Args:
            image: Image file path or PIL Image object
            
        Returns:
            Preprocessed image tensor or processed inputs for DINOv2
        """
        if isinstance(image, str):
            # Load image from file path
            image = Image.open(image).convert('RGB')
        elif isinstance(image, Image.Image):
            # Convert to RGB if not already
            image = image.convert('RGB')
        else:
            raise ValueError("Image must be a file path string or PIL Image")
        
        if self.model_name.lower() == 'dinov2':
            # Use DINOv2 processor
            inputs = self.processor(images=image, return_tensors="pt")
            return inputs
        else:
            # Apply traditional preprocessing
            tensor = self.preprocess(image)
            return tensor
    
    def extract_features(self, 
                        images: Union[List[str], List[Image.Image], torch.Tensor],
                        batch_size: int = None) -> np.ndarray:
        """
        Extract features from a batch of images
        
        Args:
            images: List of image paths, PIL Images, or preprocessed tensor
            batch_size: Batch size for processing (if None, process all at once)
            
        Returns:
            Feature vectors as numpy array
        """
        if self.model_name.lower() == 'dinov2':
            return self._extract_features_dinov2(images, batch_size)
        else:
            return self._extract_features_resnet(images, batch_size)
    
    def _extract_features_dinov2(self, images, batch_size=None) -> np.ndarray:
        """Extract features using DINOv2"""
        all_features = []
        
        # Process images individually or in small batches for DINOv2
        if not isinstance(images, list):
            images = [images]
            
        for img in images:
            # Preprocess single image
            if isinstance(img, str):
                pil_image = Image.open(img).convert('RGB')
            elif isinstance(img, Image.Image):
                pil_image = img.convert('RGB')
            else:
                raise ValueError("Image must be a file path string or PIL Image")
            
            # Use DINOv2 processor
            inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
            
            # Extract features
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Get the last hidden state and average pool
                features = outputs.last_hidden_state.mean(dim=1)
                all_features.append(features.cpu().numpy())
        
        return np.vstack(all_features)
    
    def _extract_features_resnet(self, images, batch_size=None) -> np.ndarray:
        """Extract features using ResNet50"""
        if isinstance(images, torch.Tensor):
            # Already preprocessed tensor
            image_batch = images
        else:
            # Preprocess images
            processed_images = []
            for img in images:
                processed_img = self.preprocess_image(img)
                processed_images.append(processed_img)
            
            image_batch = torch.stack(processed_images)
        
        # Move to device
        image_batch = image_batch.to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model(image_batch)
            
            # Squeeze to remove extra dimensions and flatten
            if features.dim() > 2:
                features = features.squeeze()
            
            # Handle single image case
            if features.dim() == 1:
                features = features.unsqueeze(0)
            
            # Convert to numpy and move to CPU
            features = features.cpu().numpy()
        
        return features
    
    def extract_single_feature(self, image: Union[str, Image.Image]) -> List[float]:
        """
        Extract features from a single image
        
        Args:
            image: Image file path or PIL Image object
            
        Returns:
            Feature vector as list of floats
        """
        features = self.extract_features([image])
        return features[0].tolist()
    
    def extract_features_batch(self, 
                              image_paths: List[str], 
                              batch_size: int = 32) -> List[List[float]]:
        """
        Extract features from multiple images in batches
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for processing
            
        Returns:
            List of feature vectors
        """
        all_features = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            
            try:
                # Extract features for this batch
                batch_features = self.extract_features(batch_paths)
                all_features.extend(batch_features.tolist())
                
            except Exception as e:
                print(f"Error processing batch {i//batch_size + 1}: {e}")
                # Add zero vectors for failed batch
                zero_vector = [0.0] * 2048  # ResNet50 feature dimension
                all_features.extend([zero_vector] * len(batch_paths))
        
        return all_features
    
    def get_model_info(self) -> dict:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary containing model information
        """
        return {
            "model_name": self.model_name,
            "weights": self.weights,
            "device": str(self.device),
            "feature_dimension": 2048,  # ResNet50 feature dimension
            "input_size": (IMAGE_SIZE, IMAGE_SIZE),
            "resize_size": RESIZE_SIZE
        }
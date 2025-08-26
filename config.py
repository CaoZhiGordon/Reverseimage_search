"""
Configuration file for Image Search with PyTorch and Milvus
"""

# Milvus Setup Arguments
COLLECTION_NAME = 'image_search'  # Collection name
DIMENSION = 768  # Embedding vector size (DINOv2 feature dimension)
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
# Use Milvus Lite for local demo
MILVUS_URI = "./milvus_demo.db"  # Local file-based Milvus Lite

# Model Arguments
MODEL_NAME = 'dinov2'
MODEL_WEIGHTS = 'facebook/dinov2-base'  # DINOv2 model from Hugging Face

# Enhanced Model Configurations for Fine-tuning Experiments
MODEL_CONFIGS = {
    'dinov2_base': {
        'name': 'DINOv2 Base',
        'architecture': 'dinov2',
        'dimension': 768,
        'metric_type': 'L2',
        'normalize': True,
        'pretrained': True,
        'model_path': 'facebook/dinov2-base',
        'description': 'Facebook DINOv2 基础模型，自监督学习'
    },
    'resnet50_baseline': {
        'name': 'ResNet50 Baseline',
        'architecture': 'resnet50',
        'dimension': 2048,
        'metric_type': 'L2',
        'normalize': False,
        'pretrained': True,
        'description': '基础ResNet50模型'
    },
    'resnet50_attention': {
        'name': 'ResNet50 + Attention',
        'architecture': 'resnet50_cbam',
        'dimension': 2048,
        'metric_type': 'L2',
        'normalize': True,
        'pretrained': True,
        'description': 'ResNet50 + CBAM注意力机制'
    },
    'resnet50_attention_optimized': {
        'name': 'ResNet50 + Optimized Attention',
        'architecture': 'resnet50_cbam_optimized',
        'dimension': 512,  # 降维提高效果
        'metric_type': 'COSINE',  # 使用余弦相似度
        'normalize': True,
        'pretrained': True,
        'description': '优化的ResNet50 + CBAM注意力机制'
    },
    'resnet50_triplet': {
        'name': 'ResNet50 + Triplet Loss',
        'architecture': 'resnet50_triplet',
        'dimension': 512,  # 降维以提高效果
        'metric_type': 'L2',
        'normalize': True,
        'pretrained': True,
        'description': 'ResNet50 + 三元组损失训练'
    },
    'resnet50_arcface': {
        'name': 'ResNet50 + ArcFace',
        'architecture': 'resnet50_arcface',
        'dimension': 512,
        'metric_type': 'COSINE',
        'normalize': True,
        'pretrained': True,
        'description': 'ResNet50 + ArcFace度量学习'
    },
    'resnet50_center_loss': {
        'name': 'ResNet50 + Center Loss',
        'architecture': 'resnet50_center',
        'dimension': 512,
        'metric_type': 'L2',
        'normalize': True,
        'pretrained': True,
        'description': 'ResNet50 + 中心损失'
    }
}

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 32,
    'learning_rate': 0.001,
    'epochs': 50,
    'patience': 10,  # Early stopping
    'margin': 0.3,   # For triplet loss
    'num_classes': None,  # Will be set based on dataset
    'embedding_dim': 512,
    'arcface_s': 30.0,
    'arcface_m': 0.50
}

# Data Processing Arguments
BATCH_SIZE = 128
IMAGE_SIZE = 224
RESIZE_SIZE = 256

# Search Arguments
TOP_K = 20  # 增加返回结果数量
SEARCH_NPROBE = 256  # 增加搜索精度

# Index Parameters
INDEX_TYPE = "IVF_FLAT"
METRIC_TYPE = "L2"
NLIST = 8192  # 减少分区数量，提高召回率

# Data Paths (can be customized)
DEFAULT_DATASET_URL = 'https://drive.google.com/uc?id=1OYDHLEy992qu5C4C8HV5uDIkOWRTAR1_'
DEFAULT_OUTPUT_PATH = './paintings.zip'
DEFAULT_EXTRACT_PATH = './paintings'
DEFAULT_SEARCH_PATH = './test_images'

# File Extensions
SUPPORTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
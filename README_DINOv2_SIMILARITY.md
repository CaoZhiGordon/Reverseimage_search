# DINOv2 Image Similarity Search Tool

A comprehensive tool for finding similar images using DINOv2 embeddings. This tool provides both command-line interface and programmatic API for image similarity search with visualization capabilities.

## Features

- **DINOv2-based similarity search**: Uses state-of-the-art DINOv2 model for robust image feature extraction
- **Custom directory support**: Search through any directory of images
- **Visualization**: Display query image and similar results with similarity scores
- **Batch processing**: Save and load embeddings for efficient repeated searches
- **Multiple device support**: CPU, CUDA, and MPS (Apple Silicon) support
- **Flexible configuration**: Customizable model paths, device selection, and search parameters

## Installation

### Prerequisites

- Python 3.8+
- PyTorch
- Transformers
- PIL (Pillow)
- Matplotlib
- NumPy

### Install Dependencies

```bash
pip install torch torchvision transformers pillow matplotlib numpy
```

### Model Setup

The tool expects a DINOv2 model in the `dinov2-base/` directory. If you don't have it:

1. Download the DINOv2 model:
```bash
# Option 1: Download from Hugging Face
git clone https://huggingface.co/facebook/dinov2-base dinov2-base

# Option 2: Use the local model if available
# The tool will automatically use the model in ./dinov2-base/
```

## Usage

### Command Line Interface

#### Basic Usage

```bash
python dinov2_image_similarity.py --directory /path/to/images --query /path/to/query.jpg
```

#### Advanced Usage

```bash
python dinov2_image_similarity.py \
    --directory /path/to/images \
    --query /path/to/query.jpg \
    --top_k 5 \
    --model_path /path/to/dinov2-base \
    --device cuda \
    --save_embeddings embeddings.npy
```

#### Load Precomputed Embeddings

```bash
python dinov2_image_similarity.py \
    --directory /path/to/images \
    --query /path/to/query.jpg \
    --load_embeddings embeddings.npy \
    --top_k 3
```

#### Search Without Visualization

```bash
python dinov2_image_similarity.py \
    --directory /path/to/images \
    --query /path/to/query.jpg \
    --no_visualization
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--directory`, `-d` | Directory containing images to search | Required |
| `--query`, `-q` | Path to query image | Required |
| `--top_k`, `-k` | Number of similar images to return | 5 |
| `--model_path`, `-m` | Path to DINOv2 model | `./dinov2-base/` |
| `--device` | Device: auto, cpu, cuda, mps | auto |
| `--save_embeddings`, `-s` | Save embeddings to .npy file | None |
| `--load_embeddings`, `-l` | Load embeddings from .npy file | None |
| `--no_visualization` | Skip visualization | False |

### Programmatic Usage

#### Basic Example

```python
from dinov2_image_similarity import DINOv2ImageSimilarity

# Initialize the engine
engine = DINOv2ImageSimilarity()

# Get images from directory
image_paths = engine.get_image_paths_from_directory("/path/to/images")

# Compute embeddings
embeddings, valid_paths = engine.compute_embeddings(image_paths)

# Compute query embedding
query_embedding = engine.compute_single_embedding("/path/to/query.jpg")

# Find similar images
similar_images = engine.find_similar_images(
    query_embedding, embeddings, valid_paths, top_k=5
)

# Print results
engine.print_similarity_results("/path/to/query.jpg", similar_images)

# Visualize results
engine.visualize_results("/path/to/query.jpg", similar_images)
```

#### Custom Settings

```python
# Initialize with custom settings
engine = DINOv2ImageSimilarity(
    model_path="/path/to/dinov2-model",
    device="cuda"  # or "cpu", "mps", "auto"
)
```

#### Save and Load Embeddings

```python
import numpy as np

# Save embeddings
embeddings, valid_paths = engine.compute_embeddings(image_paths)
np.save("embeddings.npy", embeddings)

# Load embeddings later
loaded_embeddings = np.load("embeddings.npy")
```

#### Compute Similarity Matrix

```python
# Compute pairwise similarities for all images
similarity_matrix = engine.compute_similarity_matrix(embeddings, valid_paths)
print(f"Similarity matrix shape: {similarity_matrix.shape}")
```

## Examples

### Demo Script

Run the demo script to see example usage patterns:

```bash
python demo_similarity_search.py
```

### Example Usage Script

Run the example usage script for programmatic examples:

```bash
python example_usage.py
```

## Supported Image Formats

- PNG (.png)
- JPEG (.jpg, .jpeg)
- BMP (.bmp)
- TIFF (.tiff)
- WebP (.webp)

## Performance Tips

1. **Use GPU**: Set `--device cuda` for faster processing on NVIDIA GPUs
2. **Save embeddings**: Use `--save_embeddings` to avoid recomputing embeddings
3. **Batch processing**: The tool processes images in batches to manage memory
4. **Skip visualization**: Use `--no_visualization` for faster batch processing

## Troubleshooting

### Common Issues

1. **Model not found**: Ensure the DINOv2 model is in the correct location
2. **CUDA out of memory**: Reduce batch size or use CPU
3. **No images found**: Check that the directory contains supported image formats
4. **Import errors**: Install required dependencies

### Error Messages

- `Directory does not exist`: Check the directory path
- `No supported image files found`: Ensure directory contains valid images
- `Error loading model`: Check model path and format
- `CUDA out of memory`: Use CPU or reduce batch size

## Technical Details

### DINOv2 Model

The tool uses the DINOv2-base model which:
- Produces 768-dimensional embeddings
- Uses global average pooling of the last hidden state
- Applies L2 normalization for cosine similarity computation

### Similarity Computation

1. **Feature extraction**: DINOv2 extracts features from input images
2. **Global pooling**: Average pooling over spatial dimensions
3. **Normalization**: L2 normalization of embeddings
4. **Similarity**: Cosine similarity between normalized embeddings

### Memory Management

- Images are processed in batches (default: 16 images per batch)
- Embeddings are computed on the specified device
- Results are moved to CPU for numpy operations

## Contributing

Feel free to submit issues and enhancement requests!

## License

This project is based on the DINOv2 model from Meta AI. Please refer to the original DINOv2 license for model usage terms.

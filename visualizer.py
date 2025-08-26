"""
Visualizer for displaying image search results
"""

import os
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

from image_searcher import SearchResult


class ImageSearchVisualizer:
    """Visualize image search results"""
    
    def __init__(self, figsize: Tuple[int, int] = (20, 10)):
        """
        Initialize the visualizer
        
        Args:
            figsize: Figure size for matplotlib plots
        """
        self.figsize = figsize
    
    def visualize_search_results(self,
                                query_image_paths: List[str],
                                search_results: List[List[SearchResult]],
                                search_time: float,
                                save_path: Optional[str] = None,
                                show_plot: bool = True) -> None:
        """
        Visualize search results for multiple query images
        
        Args:
            query_image_paths: List of query image paths
            search_results: List of search results for each query
            search_time: Time taken for the search
            save_path: Path to save the visualization (optional)
            show_plot: Whether to display the plot
        """
        if not query_image_paths or not search_results:
            print("No data to visualize")
            return
        
        num_queries = len(query_image_paths)
        max_results = max(len(results) for results in search_results) if search_results else 0
        
        if max_results == 0:
            print("No search results to display")
            return
        
        # Create subplot grid: rows = num_queries, cols = 1 (query) + max_results (results)
        fig, axes = plt.subplots(
            num_queries, 
            max_results + 1, 
            figsize=self.figsize, 
            squeeze=False
        )
        
        # Plot results for each query
        for query_idx, (query_path, results) in enumerate(zip(query_image_paths, search_results)):
            # Plot query image
            self._plot_query_image(axes[query_idx][0], query_path, search_time)
            
            # Plot result images
            for result_idx, result in enumerate(results):
                if result_idx + 1 < axes.shape[1]:
                    self._plot_result_image(
                        axes[query_idx][result_idx + 1], 
                        result
                    )
            
            # Hide unused subplot axes
            for col_idx in range(len(results) + 1, axes.shape[1]):
                axes[query_idx][col_idx].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Search result visualization saved to: {save_path}")
        
        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def _plot_query_image(self, ax, query_path: str, search_time: float) -> None:
        """
        Plot a query image
        
        Args:
            ax: Matplotlib axis
            query_path: Path to the query image
            search_time: Search time to display in title
        """
        try:
            image = Image.open(query_path).convert('RGB')
            ax.imshow(image)
            ax.set_axis_off()
            ax.set_title(f'Query Image\nSearch Time: {search_time:.4f}s', 
                        fontsize=12, fontweight='bold')
        except Exception as e:
            ax.text(0.5, 0.5, f'Error loading\nquery image:\n{e}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
    
    def _plot_result_image(self, ax, result: SearchResult) -> None:
        """
        Plot a search result image
        
        Args:
            ax: Matplotlib axis
            result: SearchResult object
        """
        try:
            image = Image.open(result.filepath).convert('RGB')
            ax.imshow(image)
            ax.set_axis_off()
            ax.set_title(f'Distance: {result.distance:.4f}\nScore: {result.score:.4f}', 
                        fontsize=10)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error loading\nresult image:\n{e}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
    
    def visualize_single_search(self,
                               query_image_path: str,
                               search_results: List[SearchResult],
                               search_time: float,
                               save_path: Optional[str] = None,
                               show_plot: bool = True) -> None:
        """
        Visualize search results for a single query image
        
        Args:
            query_image_path: Path to the query image
            search_results: List of search results
            search_time: Time taken for the search
            save_path: Path to save the visualization (optional)
            show_plot: Whether to display the plot
        """
        self.visualize_search_results(
            [query_image_path],
            [search_results],
            search_time,
            save_path,
            show_plot
        )
    
    def create_image_grid(self,
                         image_paths: List[str],
                         titles: Optional[List[str]] = None,
                         grid_size: Optional[Tuple[int, int]] = None,
                         save_path: Optional[str] = None,
                         show_plot: bool = True) -> None:
        """
        Create a grid of images
        
        Args:
            image_paths: List of image paths
            titles: Optional titles for each image
            grid_size: Optional grid size (rows, cols). If None, auto-calculated
            save_path: Path to save the visualization (optional)
            show_plot: Whether to display the plot
        """
        if not image_paths:
            print("No images to display")
            return
        
        num_images = len(image_paths)
        
        # Calculate grid size if not provided
        if grid_size is None:
            cols = int(np.ceil(np.sqrt(num_images)))
            rows = int(np.ceil(num_images / cols))
            grid_size = (rows, cols)
        
        rows, cols = grid_size
        
        # Create subplot grid
        fig, axes = plt.subplots(rows, cols, figsize=self.figsize, squeeze=False)
        
        # Plot images
        for idx, image_path in enumerate(image_paths):
            row = idx // cols
            col = idx % cols
            
            try:
                image = Image.open(image_path).convert('RGB')
                axes[row][col].imshow(image)
                axes[row][col].set_axis_off()
                
                # Set title if provided
                if titles and idx < len(titles):
                    axes[row][col].set_title(titles[idx], fontsize=10)
                
            except Exception as e:
                axes[row][col].text(0.5, 0.5, f'Error loading\nimage:\n{e}', 
                                  ha='center', va='center', transform=axes[row][col].transAxes)
                axes[row][col].set_axis_off()
        
        # Hide unused subplots
        for idx in range(num_images, rows * cols):
            row = idx // cols
            col = idx % cols
            axes[row][col].set_visible(False)
        
        plt.tight_layout()
        
        # Save plot if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Image grid saved to: {save_path}")
        
        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def plot_distance_distribution(self,
                                  search_results: List[SearchResult],
                                  title: str = "Distance Distribution",
                                  save_path: Optional[str] = None,
                                  show_plot: bool = True) -> None:
        """
        Plot distribution of distances in search results
        
        Args:
            search_results: List of search results
            title: Title for the plot
            save_path: Path to save the plot (optional)
            show_plot: Whether to display the plot
        """
        if not search_results:
            print("No search results to plot")
            return
        
        distances = [result.distance for result in search_results]
        
        plt.figure(figsize=(10, 6))
        plt.hist(distances, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Distance')
        plt.ylabel('Frequency')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        plt.axvline(mean_dist, color='red', linestyle='--', 
                   label=f'Mean: {mean_dist:.4f}')
        plt.axvline(mean_dist + std_dist, color='orange', linestyle='--', 
                   label=f'Mean + Std: {mean_dist + std_dist:.4f}')
        plt.legend()
        
        # Save plot if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Distance distribution plot saved to: {save_path}")
        
        # Show plot if requested
        if show_plot:
            plt.show()
        else:
            plt.close()


def visualize_search(query_image_paths: List[str],
                    search_results: List[List[SearchResult]],
                    search_time: float,
                    save_path: str = 'search_result.png') -> None:
    """
    Convenience function to visualize search results
    
    Args:
        query_image_paths: List of query image paths
        search_results: List of search results for each query
        search_time: Time taken for the search
        save_path: Path to save the visualization
    """
    visualizer = ImageSearchVisualizer()
    visualizer.visualize_search_results(
        query_image_paths,
        search_results,
        search_time,
        save_path=save_path,
        show_plot=True
    )
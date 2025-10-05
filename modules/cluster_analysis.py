"""
Optimized cluster analysis module for face embedding clustering.

This module provides efficient clustering algorithms for face embeddings,
with improved memory usage, error handling, and performance optimizations.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from typing import Optional, Tuple, Union
import logging
from functools import lru_cache

# Configure logging
logger = logging.getLogger(__name__)


def find_cluster_centroids(
    embeddings: np.ndarray, 
    max_k: int = 10, 
    min_k: int = 2,
    method: str = 'silhouette',
    random_state: int = 42,
    n_init: int = 10
) -> Optional[np.ndarray]:
    """
    Find optimal cluster centroids using either silhouette analysis or elbow method.
    
    Args:
        embeddings: Face embeddings array of shape (n_samples, n_features)
        max_k: Maximum number of clusters to consider
        min_k: Minimum number of clusters to consider  
        method: Method to use ('silhouette' or 'elbow')
        random_state: Random state for reproducible results
        n_init: Number of initializations for KMeans
        
    Returns:
        Optimal cluster centroids array or None if error occurs
        
    Raises:
        ValueError: If invalid parameters are provided
        RuntimeError: If clustering fails
    """
    # Input validation
    if not isinstance(embeddings, np.ndarray) or embeddings.size == 0:
        raise ValueError("Embeddings must be a non-empty numpy array")
    
    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array")
        
    n_samples = embeddings.shape[0]
    
    if min_k < 1 or max_k < min_k:
        raise ValueError("Invalid k range: min_k >= 1 and max_k >= min_k")
        
    if n_samples < max_k:
        logger.warning(f"Not enough samples ({n_samples}) for max_k={max_k}")
        max_k = min(n_samples, max_k)
    
    if max_k < min_k:
        logger.warning("Insufficient samples for clustering")
        return None
    
    try:
        if method == 'silhouette':
            return _find_optimal_centroids_silhouette(
                embeddings, min_k, max_k, random_state, n_init
            )
        elif method == 'elbow':
            return _find_optimal_centroids_elbow(
                embeddings, min_k, max_k, random_state, n_init
            )
        else:
            raise ValueError(f"Unknown method: {method}")
            
    except Exception as e:
        logger.error(f"Clustering failed: {str(e)}")
        raise RuntimeError(f"Clustering failed: {str(e)}")


def _find_optimal_centroids_silhouette(
    embeddings: np.ndarray, 
    min_k: int, 
    max_k: int, 
    random_state: int,
    n_init: int
) -> np.ndarray:
    """Find optimal centroids using silhouette analysis (more reliable than elbow)."""
    best_score = -1
    best_centroids = None
    
    # Use range starting from min_k (silhouette requires at least 2 clusters)
    k_range = range(max(2, min_k), max_k + 1)
    
    for k in k_range:
        kmeans = KMeans(
            n_clusters=k, 
            random_state=random_state,
            n_init=n_init,
            max_iter=300,
            algorithm='lloyd'  # More stable than 'auto'
        )
        
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Skip if all points assigned to same cluster
        if len(np.unique(cluster_labels)) < 2:
            continue
            
        score = silhouette_score(embeddings, cluster_labels)
        
        if score > best_score:
            best_score = score
            best_centroids = kmeans.cluster_centers_.copy()
    
    if best_centroids is None:
        logger.warning("No valid clustering found with silhouette method")
        # Fallback to simple 2-cluster solution
        kmeans = KMeans(n_clusters=2, random_state=random_state, n_init=n_init)
        kmeans.fit(embeddings)
        best_centroids = kmeans.cluster_centers_
    
    logger.info(f"Optimal clustering found with {len(best_centroids)} clusters (silhouette score: {best_score:.3f})")
    return best_centroids


def _find_optimal_centroids_elbow(
    embeddings: np.ndarray, 
    min_k: int, 
    max_k: int, 
    random_state: int,
    n_init: int
) -> np.ndarray:
    """Find optimal centroids using elbow method (legacy approach)."""
    inertias = []
    centroids_list = []
    
    k_range = range(min_k, max_k + 1)
    
    for k in k_range:
        kmeans = KMeans(
            n_clusters=k, 
            random_state=random_state,
            n_init=n_init,
            max_iter=300
        )
        kmeans.fit(embeddings)
        inertias.append(kmeans.inertia_)
        centroids_list.append(kmeans.cluster_centers_)
    
    if len(inertias) < 2:
        return centroids_list[0] if centroids_list else None
    
    # Find elbow using rate of change
    diffs = [inertias[i] - inertias[i+1] for i in range(len(inertias)-1)]
    
    if not diffs:
        return centroids_list[0]
    
    optimal_index = diffs.index(max(diffs))
    optimal_k = min_k + optimal_index + 1
    
    logger.info(f"Optimal clustering found with {optimal_k} clusters (elbow method)")
    return centroids_list[optimal_index + 1] if optimal_index + 1 < len(centroids_list) else centroids_list[-1]


def find_closest_centroid(
    centroids: Union[list, np.ndarray], 
    normed_face_embedding: Union[list, np.ndarray]
) -> Optional[Tuple[int, np.ndarray]]:
    """
    Find the closest centroid to a given face embedding using cosine similarity.
    
    Args:
        centroids: Array of cluster centroids of shape (n_centroids, n_features)
        normed_face_embedding: Normalized face embedding vector of shape (n_features,)
        
    Returns:
        Tuple of (closest_centroid_index, closest_centroid_vector) or None if error
        
    Raises:
        ValueError: If invalid inputs are provided
    """
    # Input validation and conversion
    try:
        centroids = np.asarray(centroids, dtype=np.float32)
        normed_face_embedding = np.asarray(normed_face_embedding, dtype=np.float32)
    except (ValueError, TypeError) as e:
        logger.error(f"Invalid input arrays: {str(e)}")
        raise ValueError(f"Invalid input arrays: {str(e)}")
    
    # Validate shapes
    if centroids.ndim != 2 or centroids.size == 0:
        raise ValueError("Centroids must be a non-empty 2D array")
        
    if normed_face_embedding.ndim != 1 or normed_face_embedding.size == 0:
        raise ValueError("Face embedding must be a non-empty 1D array")
        
    if centroids.shape[1] != normed_face_embedding.shape[0]:
        raise ValueError(
            f"Dimension mismatch: centroids have {centroids.shape[1]} features, "
            f"embedding has {normed_face_embedding.shape[0]} features"
        )
    
    try:
        # Ensure embeddings are normalized for cosine similarity
        embedding_norm = np.linalg.norm(normed_face_embedding)
        if embedding_norm == 0:
            logger.warning("Zero-norm embedding detected")
            return None
            
        if embedding_norm != 1.0:
            normed_face_embedding = normed_face_embedding / embedding_norm
        
        # Normalize centroids if needed
        centroid_norms = np.linalg.norm(centroids, axis=1)
        zero_norm_mask = centroid_norms == 0
        
        if np.any(zero_norm_mask):
            logger.warning(f"Found {np.sum(zero_norm_mask)} zero-norm centroids")
            # Handle zero-norm centroids
            valid_mask = ~zero_norm_mask
            if not np.any(valid_mask):
                logger.error("All centroids have zero norm")
                return None
            centroids = centroids[valid_mask]
            centroid_norms = centroid_norms[valid_mask]
        
        # Normalize centroids for cosine similarity
        normalized_centroids = centroids / centroid_norms[:, np.newaxis]
        
        # Calculate cosine similarities
        similarities = np.dot(normalized_centroids, normed_face_embedding)
        
        # Find closest centroid
        closest_centroid_index = np.argmax(similarities)
        closest_centroid = centroids[closest_centroid_index]
        
        logger.debug(f"Found closest centroid at index {closest_centroid_index} "
                    f"with similarity {similarities[closest_centroid_index]:.3f}")
        
        return closest_centroid_index, closest_centroid
        
    except Exception as e:
        logger.error(f"Error finding closest centroid: {str(e)}")
        return None


@lru_cache(maxsize=128)
def _validate_embedding_shape(shape: Tuple[int, ...]) -> bool:
    """Cache embedding shape validation for performance."""
    return len(shape) == 1 and shape[0] > 0
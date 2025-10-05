"""
Optimized face analysis module for face detection, clustering, and mapping.

This module provides efficient face analysis capabilities with improved memory usage,
error handling, and performance optimizations for face detection and clustering.
"""

import os
import shutil
from typing import Optional, List, Dict, Union, Tuple, Generator
from functools import lru_cache
import logging
import gc
import insightface

import cv2
import numpy as np
import modules.globals
from tqdm import tqdm
from modules.typing import Frame
from modules.cluster_analysis import find_cluster_centroids, find_closest_centroid
from modules.utilities import get_temp_directory_path, create_temp, extract_frames, clean_temp, get_temp_frame_paths
from pathlib import Path

# Configure logging
logger = logging.getLogger(__name__)

# Global face analyzer instance
FACE_ANALYSER: Optional[insightface.app.FaceAnalysis] = None

# Type definitions
FaceData = Dict[str, Union[np.ndarray, float, List[float]]]
FrameFaceData = Dict[str, Union[int, List[FaceData], str]]
FaceMap = Dict[str, Union[int, Dict, List]]


@lru_cache(maxsize=1)
def get_face_analyser() -> insightface.app.FaceAnalysis:
    """
    Get or initialize the face analyzer with caching.
    
    Returns:
        Initialized face analyzer instance
        
    Raises:
        RuntimeError: If face analyzer initialization fails
    """
    global FACE_ANALYSER
    
    if FACE_ANALYSER is None:
        try:
            logger.info("Initializing face analyzer...")
            FACE_ANALYSER = insightface.app.FaceAnalysis(
                name='buffalo_l', 
                providers=modules.globals.execution_providers
            )
            FACE_ANALYSER.prepare(ctx_id=0, det_size=(640, 640))
            logger.info("Face analyzer initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize face analyzer: {str(e)}")
            raise RuntimeError(f"Face analyzer initialization failed: {str(e)}")
    
    return FACE_ANALYSER


def get_one_face(frame: Frame) -> Optional[FaceData]:
    """
    Extract the leftmost face from a frame.
    
    Args:
        frame: Input image frame
        
    Returns:
        Face data dictionary or None if no face found
        
    Raises:
        ValueError: If frame is invalid
    """
    if frame is None or frame.size == 0:
        raise ValueError("Invalid frame provided")
    
    try:
        faces = get_face_analyser().get(frame)
        if not faces:
            logger.debug("No faces detected in frame")
            return None
        
        # Return the leftmost face (smallest x coordinate)
        leftmost_face = min(faces, key=lambda x: x.bbox[0])
        logger.debug(f"Found {len(faces)} faces, returning leftmost")
        return leftmost_face
        
    except Exception as e:
        logger.error(f"Error detecting face: {str(e)}")
        return None


def get_many_faces(frame: Frame) -> Optional[List[FaceData]]:
    """
    Extract all faces from a frame.
    
    Args:
        frame: Input image frame
        
    Returns:
        List of face data dictionaries or None if error occurs
        
    Raises:
        ValueError: If frame is invalid
    """
    if frame is None or frame.size == 0:
        raise ValueError("Invalid frame provided")
    
    try:
        faces = get_face_analyser().get(frame)
        logger.debug(f"Detected {len(faces) if faces else 0} faces")
        return faces if faces else []
        
    except Exception as e:
        logger.error(f"Error detecting faces: {str(e)}")
        return None


def has_valid_map() -> bool:
    """
    Check if there are valid source-target mappings.
    
    Returns:
        True if valid mappings exist, False otherwise
    """
    try:
        return any(
            "source" in mapping and "target" in mapping 
            for mapping in modules.globals.source_target_map
        )
    except (AttributeError, TypeError):
        logger.warning("Invalid source_target_map structure")
        return False


def default_source_face() -> Optional[FaceData]:
    """
    Get the default source face from mappings.
    
    Returns:
        Default source face data or None if not found
    """
    try:
        for mapping in modules.globals.source_target_map:
            if "source" in mapping and mapping["source"]:
                return mapping['source']['face']
    except (AttributeError, TypeError, KeyError) as e:
        logger.error(f"Error getting default source face: {str(e)}")
    
    return None


def simplify_maps() -> None:
    """
    Create simplified mapping for faster processing.
    
    Raises:
        RuntimeError: If simplification fails
    """
    try:
        centroids = []
        faces = []
        
        for mapping in modules.globals.source_target_map:
            if "source" in mapping and "target" in mapping:
                if (mapping["target"] and "face" in mapping["target"] and 
                    mapping["source"] and "face" in mapping["source"]):
                    centroids.append(mapping['target']['face'].normed_embedding)
                    faces.append(mapping['source']['face'])
        
        modules.globals.simple_map = {
            'source_faces': faces, 
            'target_embeddings': centroids
        }
        
        logger.info(f"Simplified {len(faces)} face mappings")
        
    except Exception as e:
        logger.error(f"Error simplifying maps: {str(e)}")
        raise RuntimeError(f"Map simplification failed: {str(e)}")


def add_blank_map() -> bool:
    """
    Add a blank mapping entry.
    
    Returns:
        True if successful, False otherwise
    """
    try:
        max_id = -1
        if modules.globals.source_target_map:
            max_id = max(
                mapping.get('id', -1) 
                for mapping in modules.globals.source_target_map
            )
        
        modules.globals.source_target_map.append({'id': max_id + 1})
        logger.debug(f"Added blank map with id {max_id + 1}")
        return True
        
    except Exception as e:
        logger.error(f"Error adding blank map: {str(e)}")
        return False


def get_unique_faces_from_target_image() -> bool:
    """
    Extract unique faces from target image and create mappings.
    
    Returns:
        True if successful, False otherwise
        
    Raises:
        ValueError: If target path is invalid
        RuntimeError: If face extraction fails
    """
    try:
        if not modules.globals.target_path or not os.path.exists(modules.globals.target_path):
            raise ValueError("Invalid target path")
        
        modules.globals.source_target_map = []
        target_frame = cv2.imread(modules.globals.target_path)
        
        if target_frame is None:
            raise ValueError("Could not load target image")
        
        faces = get_many_faces(target_frame)
        if not faces:
            logger.warning("No faces detected in target image")
            return False
        
        for i, face in enumerate(faces):
            x_min, y_min, x_max, y_max = face['bbox']
            
            # Ensure valid bounding box
            h, w = target_frame.shape[:2]
            x_min, y_min = max(0, int(x_min)), max(0, int(y_min))
            x_max, y_max = min(w, int(x_max)), min(h, int(y_max))
            
            if x_max > x_min and y_max > y_min:
                face_crop = target_frame[y_min:y_max, x_min:x_max]
                
                modules.globals.source_target_map.append({
                    'id': i,
                    'target': {
                        'cv2': face_crop,
                        'face': face
                    }
                })
        
        logger.info(f"Extracted {len(modules.globals.source_target_map)} unique faces from target image")
        return True
        
    except Exception as e:
        logger.error(f"Error extracting faces from target image: {str(e)}")
        return False


def _process_frame_batch(frame_paths: List[str], batch_size: int = 50) -> Generator[FrameFaceData, None, None]:
    """
    Process frames in batches to optimize memory usage.
    
    Args:
        frame_paths: List of frame file paths
        batch_size: Number of frames to process at once
        
    Yields:
        Frame face data dictionaries
    """
    for i in range(0, len(frame_paths), batch_size):
        batch_paths = frame_paths[i:i + batch_size]
        
        for j, frame_path in enumerate(batch_paths):
            try:
                frame = cv2.imread(frame_path)
                if frame is None:
                    logger.warning(f"Could not load frame: {frame_path}")
                    continue
                
                faces = get_many_faces(frame)
                yield {
                    'frame': i + j,
                    'faces': faces or [],
                    'location': frame_path
                }
                
                # Clean up frame from memory
                del frame
                
            except Exception as e:
                logger.error(f"Error processing frame {frame_path}: {str(e)}")
                continue
        
        # Force garbage collection after each batch
        gc.collect()


def get_unique_faces_from_target_video() -> bool:
    """
    Extract unique faces from target video using clustering with memory optimization.
    
    Returns:
        True if successful, False otherwise
        
    Raises:
        ValueError: If target path is invalid
        RuntimeError: If face extraction fails
    """
    try:
        if not modules.globals.target_path or not os.path.exists(modules.globals.target_path):
            raise ValueError("Invalid target video path")
        
        modules.globals.source_target_map = []
        
        logger.info('Creating temp resources...')
        clean_temp(modules.globals.target_path)
        create_temp(modules.globals.target_path)
        
        logger.info('Extracting frames...')
        extract_frames(modules.globals.target_path)
        
        temp_frame_paths = get_temp_frame_paths(modules.globals.target_path)
        if not temp_frame_paths:
            raise RuntimeError("No frames extracted from video")
        
        # Collect face embeddings with memory optimization
        face_embeddings = []
        frame_face_data = []
        
        logger.info("Processing frames for face detection...")
        for frame_data in tqdm(
            _process_frame_batch(temp_frame_paths, batch_size=50),
            desc="Extracting face embeddings",
            total=len(temp_frame_paths)
        ):
            # Collect embeddings from all faces in frame
            for face in frame_data['faces']:
                face_embeddings.append(face.normed_embedding)
            
            frame_face_data.append(frame_data)
        
        if not face_embeddings:
            logger.warning("No face embeddings found in video")
            return False
        
        logger.info(f"Found {len(face_embeddings)} face embeddings across {len(frame_face_data)} frames")
        
        # Find optimal centroids using clustering
        centroids = find_cluster_centroids(
            np.array(face_embeddings), 
            method='silhouette',
            max_k=min(10, len(face_embeddings) // 2)
        )
        
        if centroids is None:
            logger.error("Clustering failed")
            return False
        
        logger.info(f"Found {len(centroids)} unique face clusters")
        
        # Assign faces to centroids
        for frame_data in frame_face_data:
            for face in frame_data['faces']:
                result = find_closest_centroid(centroids, face.normed_embedding)
                if result:
                    closest_centroid_index, _ = result
                    face['target_centroid'] = closest_centroid_index
                else:
                    face['target_centroid'] = 0  # Default assignment
        
        # Initialize source-target mappings
        for i in range(len(centroids)):
            modules.globals.source_target_map.append({'id': i})
        
        # Group faces by centroid
        for i in range(len(centroids)):
            target_faces_in_frame = []
            
            for frame_data in tqdm(
                frame_face_data, 
                desc=f"Mapping faces to cluster {i + 1}/{len(centroids)}"
            ):
                cluster_faces = [
                    face for face in frame_data['faces'] 
                    if face.get('target_centroid') == i
                ]
                
                target_faces_in_frame.append({
                    'frame': frame_data['frame'],
                    'faces': cluster_faces,
                    'location': frame_data['location']
                })
            
            modules.globals.source_target_map[i]['target_faces_in_frame'] = target_faces_in_frame
        
        # Set default target faces
        _set_default_target_faces()
        
        logger.info(f"Successfully processed {len(centroids)} unique face clusters")
        return True
        
    except Exception as e:
        logger.error(f"Error extracting faces from target video: {str(e)}")
        return False


def _set_default_target_faces() -> None:
    """
    Set default target face for each mapping based on highest detection score.
    """
    try:
        for mapping in modules.globals.source_target_map:
            if 'target_faces_in_frame' not in mapping:
                continue
            
            best_face = None
            best_frame = None
            
            # Find first available face
            for frame in mapping['target_faces_in_frame']:
                if frame['faces']:
                    best_face = frame['faces'][0]
                    best_frame = frame
                    break
            
            if best_face is None:
                logger.warning(f"No faces found for mapping {mapping.get('id', 'unknown')}")
                continue
            
            # Find face with highest detection score
            for frame in mapping['target_faces_in_frame']:
                for face in frame['faces']:
                    if face.get('det_score', 0) > best_face.get('det_score', 0):
                        best_face = face
                        best_frame = frame
            
            # Extract face crop
            x_min, y_min, x_max, y_max = best_face['bbox']
            target_frame = cv2.imread(best_frame['location'])
            
            if target_frame is not None:
                h, w = target_frame.shape[:2]
                x_min, y_min = max(0, int(x_min)), max(0, int(y_min))
                x_max, y_max = min(w, int(x_max)), min(h, int(y_max))
                
                if x_max > x_min and y_max > y_min:
                    face_crop = target_frame[y_min:y_max, x_min:x_max]
                    
                    mapping['target'] = {
                        'cv2': face_crop,
                        'face': best_face
                    }
                    
                    logger.debug(f"Set default target face for mapping {mapping.get('id')} "
                               f"with detection score {best_face.get('det_score', 0):.3f}")
    
    except Exception as e:
        logger.error(f"Error setting default target faces: {str(e)}")


def dump_faces(centroids: np.ndarray, frame_face_data: List[FrameFaceData], 
               output_organized: bool = True) -> bool:
    """
    Save detected faces organized by clusters to temp directory.
    
    Args:
        centroids: Cluster centroids from face clustering
        frame_face_data: Frame face data with cluster assignments
        output_organized: Whether to organize output by clusters
        
    Returns:
        True if successful, False otherwise
    """
    try:
        temp_directory_path = get_temp_directory_path(modules.globals.target_path)
        
        if not temp_directory_path:
            logger.error("Could not get temp directory path")
            return False
        
        # Create cluster directories
        for i in range(len(centroids)):
            cluster_dir = Path(temp_directory_path) / str(i)
            
            # Clean existing directory
            if cluster_dir.exists():
                shutil.rmtree(cluster_dir)
            
            cluster_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Dumping faces to {temp_directory_path}")
        
        # Process each cluster
        for i in range(len(centroids)):
            face_count = 0
            
            for frame_data in tqdm(
                frame_face_data, 
                desc=f"Saving cluster {i + 1}/{len(centroids)} faces"
            ):
                frame = cv2.imread(frame_data['location'])
                if frame is None:
                    continue
                
                for face in frame_data['faces']:
                    if face.get('target_centroid') == i:
                        x_min, y_min, x_max, y_max = face['bbox']
                        
                        # Ensure valid bounding box
                        h, w = frame.shape[:2]
                        x_min, y_min = max(0, int(x_min)), max(0, int(y_min))
                        x_max, y_max = min(w, int(x_max)), min(h, int(y_max))
                        
                        if x_max > x_min and y_max > y_min:
                            face_crop = frame[y_min:y_max, x_min:x_max]
                            
                            if face_crop.size > 0:
                                output_path = (Path(temp_directory_path) / str(i) / 
                                             f"frame_{frame_data['frame']}_{face_count}.png")
                                
                                cv2.imwrite(str(output_path), face_crop)
                                face_count += 1
                
                # Clean up frame from memory
                del frame
            
            logger.info(f"Saved {face_count} faces for cluster {i}")
        
        logger.info("Face dumping completed successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error dumping faces: {str(e)}")
        return False


def cleanup_face_analyzer() -> None:
    """
    Clean up face analyzer resources and clear cache.
    """
    global FACE_ANALYSER
    
    try:
        if FACE_ANALYSER is not None:
            del FACE_ANALYSER
            FACE_ANALYSER = None
        
        # Clear LRU cache
        get_face_analyser.cache_clear()
        
        # Force garbage collection
        gc.collect()
        
        logger.info("Face analyzer cleanup completed")
        
    except Exception as e:
        logger.error(f"Error during cleanup: {str(e)}")


def get_face_statistics() -> Dict[str, Union[int, float]]:
    """
    Get statistics about current face mappings.
    
    Returns:
        Dictionary with mapping statistics
    """
    try:
        stats = {
            'total_mappings': len(modules.globals.source_target_map),
            'valid_mappings': 0,
            'total_faces': 0,
            'avg_faces_per_mapping': 0.0
        }
        
        for mapping in modules.globals.source_target_map:
            if 'target_faces_in_frame' in mapping:
                stats['valid_mappings'] += 1
                
                face_count = sum(
                    len(frame['faces']) 
                    for frame in mapping['target_faces_in_frame']
                )
                stats['total_faces'] += face_count
        
        if stats['valid_mappings'] > 0:
            stats['avg_faces_per_mapping'] = stats['total_faces'] / stats['valid_mappings']
        
        return stats
        
    except Exception as e:
        logger.error(f"Error getting face statistics: {str(e)}")
        return {'error': str(e)}
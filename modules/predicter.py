"""
Optimized NSFW content prediction module using OpenNSFW2.

This module provides efficient NSFW content detection for images, videos, and frames
with improved error handling, performance optimizations, and configurable parameters.
"""

import os
import time
from typing import Optional, List, Tuple, Union, Dict, Any
from functools import lru_cache
import logging
from contextlib import contextmanager

import numpy as np
import opennsfw2
from PIL import Image, ImageOps
import cv2
import modules.globals

from modules.typing import Frame

# Configure logging
logger = logging.getLogger(__name__)

# Configuration constants
DEFAULT_MAX_PROBABILITY = 0.85
DEFAULT_FRAME_INTERVAL = 100
MIN_FRAME_INTERVAL = 10
MAX_FRAME_INTERVAL = 500
DEFAULT_PREPROCESSING = opennsfw2.Preprocessing.YAHOO

# Global model instance with thread safety consideration
_model_instance: Optional[Any] = None
_model_lock = False


class NSFWPredictor:
    """
    Optimized NSFW content predictor with caching and batch processing capabilities.
    """
    
    def __init__(
        self, 
        max_probability: float = DEFAULT_MAX_PROBABILITY,
        preprocessing_method: opennsfw2.Preprocessing = DEFAULT_PREPROCESSING,
        enable_caching: bool = True
    ):
        """
        Initialize NSFW predictor with configurable parameters.
        
        Args:
            max_probability: Threshold for NSFW classification (0.0-1.0)
            preprocessing_method: Image preprocessing method
            enable_caching: Whether to enable result caching
        """
        self.max_probability = self._validate_probability(max_probability)
        self.preprocessing_method = preprocessing_method
        self.enable_caching = enable_caching
        self._prediction_cache: Dict[str, bool] = {}
        self._performance_stats = {
            'predictions': 0,
            'cache_hits': 0,
            'total_time': 0.0,
            'avg_time': 0.0
        }
        
        logger.info(f"NSFW Predictor initialized with threshold: {self.max_probability}")
    
    @staticmethod
    def _validate_probability(probability: float) -> float:
        """Validate and clamp probability threshold."""
        if not isinstance(probability, (int, float)):
            raise ValueError("Probability must be a number")
        
        return max(0.0, min(1.0, float(probability)))
    
    @contextmanager
    def _performance_timer(self):
        """Context manager for performance monitoring."""
        start_time = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start_time
            self._performance_stats['total_time'] += elapsed
            self._performance_stats['predictions'] += 1
            self._performance_stats['avg_time'] = (
                self._performance_stats['total_time'] / 
                self._performance_stats['predictions']
            )
    
    def get_model(self) -> Any:
        """
        Get or initialize the NSFW model with singleton pattern.
        
        Returns:
            Initialized OpenNSFW model
            
        Raises:
            RuntimeError: If model initialization fails
        """
        global _model_instance, _model_lock
        
        if _model_instance is None and not _model_lock:
            try:
                _model_lock = True
                logger.info("Initializing OpenNSFW model...")
                _model_instance = opennsfw2.make_open_nsfw_model()
                logger.info("OpenNSFW model initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize OpenNSFW model: {str(e)}")
                raise RuntimeError(f"Model initialization failed: {str(e)}")
            finally:
                _model_lock = False
        
        return _model_instance
    
    def predict_frame(self, target_frame: Frame, apply_color_correction: bool = None) -> bool:
        """
        Predict NSFW content in a single frame with optimizations.
        
        Args:
            target_frame: Input image frame as numpy array
            apply_color_correction: Override global color correction setting
            
        Returns:
            True if NSFW content detected, False otherwise
            
        Raises:
            ValueError: If frame is invalid
            RuntimeError: If prediction fails
        """
        if target_frame is None or target_frame.size == 0:
            raise ValueError("Invalid frame provided")
        
        if target_frame.ndim != 3:
            raise ValueError("Frame must be a 3-dimensional array")
        
        try:
            with self._performance_timer():
                # Apply color correction if enabled
                processed_frame = target_frame.copy()
                
                color_correction = (
                    apply_color_correction if apply_color_correction is not None 
                    else getattr(modules.globals, 'color_correction', False)
                )
                
                if color_correction:
                    processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Convert to PIL Image with error handling
                try:
                    image = Image.fromarray(processed_frame)
                except Exception as e:
                    logger.error(f"Failed to convert frame to PIL Image: {str(e)}")
                    raise ValueError(f"Frame conversion failed: {str(e)}")
                
                # Preprocess image
                preprocessed_image = opennsfw2.preprocess_image(
                    image, self.preprocessing_method
                )
                
                # Get model and make prediction
                model = self.get_model()
                views = np.expand_dims(preprocessed_image, axis=0)
                
                predictions = model.predict(views)
                _, probability = predictions[0]
                
                result = probability > self.max_probability
                
                logger.debug(f"NSFW prediction: {probability:.3f} "
                           f"(threshold: {self.max_probability}) -> {result}")
                
                return result
                
        except Exception as e:
            logger.error(f"Error predicting frame: {str(e)}")
            raise RuntimeError(f"Frame prediction failed: {str(e)}")
    
    def predict_image(self, target_path: str, use_cache: bool = None) -> bool:
        """
        Predict NSFW content in an image file with caching.
        
        Args:
            target_path: Path to image file
            use_cache: Override instance caching setting
            
        Returns:
            True if NSFW content detected, False otherwise
            
        Raises:
            ValueError: If path is invalid
            RuntimeError: If prediction fails
        """
        if not target_path or not isinstance(target_path, str):
            raise ValueError("Invalid target path provided")
        
        if not os.path.exists(target_path):
            raise ValueError(f"Image file not found: {target_path}")
        
        # Check cache if enabled
        use_caching = use_cache if use_cache is not None else self.enable_caching
        cache_key = f"img_{target_path}_{self.max_probability}"
        
        if use_caching and cache_key in self._prediction_cache:
            self._performance_stats['cache_hits'] += 1
            logger.debug(f"Cache hit for image: {target_path}")
            return self._prediction_cache[cache_key]
        
        try:
            with self._performance_timer():
                probability = opennsfw2.predict_image(target_path)
                result = probability > self.max_probability
                
                # Cache result if enabled
                if use_caching:
                    self._prediction_cache[cache_key] = result
                
                logger.debug(f"Image NSFW prediction for {target_path}: "
                           f"{probability:.3f} -> {result}")
                
                return result
                
        except Exception as e:
            logger.error(f"Error predicting image {target_path}: {str(e)}")
            raise RuntimeError(f"Image prediction failed: {str(e)}")
    
    def predict_video(
        self, 
        target_path: str, 
        frame_interval: int = DEFAULT_FRAME_INTERVAL,
        max_frames: Optional[int] = None,
        use_cache: bool = None
    ) -> bool:
        """
        Predict NSFW content in a video file with optimized sampling.
        
        Args:
            target_path: Path to video file
            frame_interval: Interval between sampled frames
            max_frames: Maximum number of frames to analyze
            use_cache: Override instance caching setting
            
        Returns:
            True if NSFW content detected in any frame, False otherwise
            
        Raises:
            ValueError: If path or parameters are invalid
            RuntimeError: If prediction fails
        """
        if not target_path or not isinstance(target_path, str):
            raise ValueError("Invalid target path provided")
        
        if not os.path.exists(target_path):
            raise ValueError(f"Video file not found: {target_path}")
        
        # Validate frame interval
        frame_interval = max(MIN_FRAME_INTERVAL, min(MAX_FRAME_INTERVAL, frame_interval))
        
        # Check cache if enabled
        use_caching = use_cache if use_cache is not None else self.enable_caching
        cache_key = f"vid_{target_path}_{frame_interval}_{max_frames}_{self.max_probability}"
        
        if use_caching and cache_key in self._prediction_cache:
            self._performance_stats['cache_hits'] += 1
            logger.debug(f"Cache hit for video: {target_path}")
            return self._prediction_cache[cache_key]
        
        try:
            with self._performance_timer():
                logger.info(f"Analyzing video: {target_path} "
                          f"(interval: {frame_interval}, max_frames: {max_frames})")
                
                _, probabilities = opennsfw2.predict_video_frames(
                    video_path=target_path, 
                    frame_interval=frame_interval
                )
                
                # Limit number of frames if specified
                if max_frames and len(probabilities) > max_frames:
                    probabilities = probabilities[:max_frames]
                    logger.info(f"Limited analysis to first {max_frames} frames")
                
                # Check if any frame exceeds threshold
                nsfw_frames = [p for p in probabilities if p > self.max_probability]
                result = len(nsfw_frames) > 0
                
                # Cache result if enabled
                if use_caching:
                    self._prediction_cache[cache_key] = result
                
                logger.info(f"Video analysis complete: {len(probabilities)} frames analyzed, "
                          f"{len(nsfw_frames)} NSFW frames detected -> {result}")
                
                return result
                
        except Exception as e:
            logger.error(f"Error predicting video {target_path}: {str(e)}")
            raise RuntimeError(f"Video prediction failed: {str(e)}")
    
    def predict_batch_frames(self, frames: List[Frame]) -> List[bool]:
        """
        Predict NSFW content for multiple frames efficiently.
        
        Args:
            frames: List of image frames
            
        Returns:
            List of boolean predictions for each frame
            
        Raises:
            ValueError: If frames list is invalid
        """
        if not frames or not isinstance(frames, list):
            raise ValueError("Invalid frames list provided")
        
        results = []
        
        try:
            with self._performance_timer():
                model = self.get_model()  # Initialize model once
                
                for i, frame in enumerate(frames):
                    try:
                        result = self.predict_frame(frame)
                        results.append(result)
                        logger.debug(f"Batch frame {i+1}/{len(frames)}: {result}")
                    except Exception as e:
                        logger.warning(f"Failed to predict frame {i}: {str(e)}")
                        results.append(False)  # Default to safe
                
                logger.info(f"Batch prediction complete: {len(results)} frames processed")
                return results
                
        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            raise RuntimeError(f"Batch prediction failed: {str(e)}")
    
    def get_performance_stats(self) -> Dict[str, Union[int, float]]:
        """Get performance statistics."""
        return self._performance_stats.copy()
    
    def clear_cache(self) -> int:
        """
        Clear prediction cache.
        
        Returns:
            Number of cached items cleared
        """
        cache_size = len(self._prediction_cache)
        self._prediction_cache.clear()
        logger.info(f"Cleared {cache_size} cached predictions")
        return cache_size
    
    def update_threshold(self, new_threshold: float) -> None:
        """
        Update NSFW probability threshold.
        
        Args:
            new_threshold: New threshold value (0.0-1.0)
        """
        old_threshold = self.max_probability
        self.max_probability = self._validate_probability(new_threshold)
        
        # Clear cache since threshold changed
        if old_threshold != self.max_probability:
            self.clear_cache()
            logger.info(f"Updated NSFW threshold: {old_threshold} -> {self.max_probability}")


# Global predictor instance for backward compatibility
_global_predictor = NSFWPredictor()


# Legacy function wrappers for backward compatibility
def predict_frame(target_frame: Frame) -> bool:
    """
    Legacy wrapper for frame prediction.
    
    Args:
        target_frame: Input image frame
        
    Returns:
        True if NSFW content detected, False otherwise
    """
    try:
        return _global_predictor.predict_frame(target_frame)
    except Exception as e:
        logger.error(f"Legacy predict_frame failed: {str(e)}")
        return False


def predict_image(target_path: str) -> bool:
    """
    Legacy wrapper for image prediction.
    
    Args:
        target_path: Path to image file
        
    Returns:
        True if NSFW content detected, False otherwise
    """
    try:
        return _global_predictor.predict_image(target_path)
    except Exception as e:
        logger.error(f"Legacy predict_image failed: {str(e)}")
        return False


def predict_video(target_path: str) -> bool:
    """
    Legacy wrapper for video prediction.
    
    Args:
        target_path: Path to video file
        
    Returns:
        True if NSFW content detected, False otherwise
    """
    try:
        return _global_predictor.predict_video(target_path)
    except Exception as e:
        logger.error(f"Legacy predict_video failed: {str(e)}")
        return False


# Utility functions
def get_predictor(
    max_probability: float = DEFAULT_MAX_PROBABILITY,
    enable_caching: bool = True
) -> NSFWPredictor:
    """
    Create a new NSFW predictor instance with custom configuration.
    
    Args:
        max_probability: NSFW threshold (0.0-1.0)
        enable_caching: Whether to enable result caching
        
    Returns:
        Configured NSFWPredictor instance
    """
    return NSFWPredictor(max_probability=max_probability, enable_caching=enable_caching)


def cleanup_model() -> None:
    """Clean up global model resources."""
    global _model_instance
    if _model_instance is not None:
        del _model_instance
        _model_instance = None
        logger.info("Cleaned up NSFW model resources")


# Constants for external use
MAX_PROBABILITY = DEFAULT_MAX_PROBABILITY

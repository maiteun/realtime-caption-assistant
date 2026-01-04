"""
Adaptive outlier detection module for emphasis scoring.
Uses Z-score based outlier detection with adaptive thresholding.
"""

import numpy as np


class AdaptiveOutlier:
    """Adaptive outlier detection using Z-score method."""
    
    def __init__(self, beta: float = 0.05, window_size: int = 100):
        """
        Initialize adaptive outlier detector.
        
        Args:
            beta (float): Learning rate for adaptive threshold (0-1)
            window_size (int): Size of the sliding window for statistics
        """
        self.beta = beta
        self.window_size = window_size
        self.values = []
        self.mean = 0.0
        self.std = 1.0
        self.threshold = 2.0
    
    def update(self, value: float) -> float:
        """
        Update outlier detector with new value and return z-score.
        
        Args:
            value (float): New value to process
        
        Returns:
            float: Z-score of the value
        """
        # Add to history
        self.values.append(float(value))
        
        # Keep only recent values within window
        if len(self.values) > self.window_size:
            self.values = self.values[-self.window_size:]
        
        # Calculate statistics
        if len(self.values) > 1:
            self.mean = np.mean(self.values)
            self.std = np.std(self.values)
            
            # Avoid division by zero
            if self.std < 1e-6:
                self.std = 1.0
        else:
            self.mean = float(value)
            self.std = 1.0
        
        # Calculate Z-score
        if self.std > 0:
            z_score = (float(value) - self.mean) / self.std
        else:
            z_score = 0.0
        
        # Adaptive threshold update
        is_outlier = abs(z_score) > self.threshold
        if is_outlier:
            # Increase threshold for outliers
            self.threshold = (1 - self.beta) * self.threshold + self.beta * (abs(z_score) + 0.5)
        else:
            # Gradually relax threshold
            self.threshold = (1 - self.beta) * self.threshold + self.beta * 2.0
        
        return float(z_score)
    
    def reset(self):
        """Reset the detector state."""
        self.values = []
        self.mean = 0.0
        self.std = 1.0
        self.threshold = 2.0
    
    def get_stats(self) -> dict:
        """Get current statistics."""
        return {
            'mean': float(self.mean),
            'std': float(self.std),
            'threshold': float(self.threshold),
            'window_size': len(self.values),
        }

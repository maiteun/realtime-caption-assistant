"""
Feature extraction module for audio analysis.
Extracts acoustic features like RMS energy and fundamental frequency.
"""

import numpy as np
import librosa


class FeatureExtractor:
    """Extract acoustic features from audio chunks."""
    
    def __init__(self, sample_rate: int = 16000, n_fft: int = 2048, hop_length: int = 512):
        """
        Initialize feature extractor.
        
        Args:
            sample_rate (int): Sample rate in Hz
            n_fft (int): FFT window size
            hop_length (int): Hop length for STFT
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def extract(self, audio_chunk: np.ndarray) -> tuple:
        """
        Extract features from audio chunk.
        
        Args:
            audio_chunk (np.ndarray): Audio samples
        
        Returns:
            tuple: (features dict, rms_energy, fundamental_frequency)
        """
        # Compute RMS energy
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        
        # Compute fundamental frequency using autocorrelation method
        f0 = self._estimate_f0(audio_chunk)
        
        # Additional features can be added here
        features = {
            'rms': float(rms),
            'f0': float(f0),
            'zero_crossing_rate': float(np.mean(librosa.feature.zero_crossing_rate(audio_chunk))),
        }
        
        return features, rms, f0
    
    def _estimate_f0(self, audio_chunk: np.ndarray, min_hz: int = 50, max_hz: int = 400) -> float:
        """
        Estimate fundamental frequency using autocorrelation.
        
        Args:
            audio_chunk (np.ndarray): Audio samples
            min_hz (int): Minimum frequency to search
            max_hz (int): Maximum frequency to search
        
        Returns:
            float: Estimated fundamental frequency in Hz
        """
        if len(audio_chunk) < 2:
            return 0.0
        
        # Use librosa's pyin for more robust F0 estimation
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio_chunk,
                fmin=min_hz,
                fmax=max_hz,
                sr=self.sample_rate
            )
            # Return median of non-NaN values
            valid_f0 = f0[~np.isnan(f0)]
            if len(valid_f0) > 0:
                return float(np.median(valid_f0))
            else:
                return 0.0
        except Exception:
            # Fallback to simple autocorrelation
            return self._autocorrelation_f0(audio_chunk, min_hz, max_hz)
    
    def _autocorrelation_f0(self, audio_chunk: np.ndarray, min_hz: int = 50, max_hz: int = 400) -> float:
        """
        Simple F0 estimation using autocorrelation.
        
        Args:
            audio_chunk (np.ndarray): Audio samples
            min_hz (int): Minimum frequency to search
            max_hz (int): Maximum frequency to search
        
        Returns:
            float: Estimated fundamental frequency in Hz
        """
        # Normalize
        audio_chunk = audio_chunk - np.mean(audio_chunk)
        if np.max(np.abs(audio_chunk)) > 0:
            audio_chunk = audio_chunk / np.max(np.abs(audio_chunk))
        
        # Compute autocorrelation
        autocorr = np.correlate(audio_chunk, audio_chunk, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / autocorr[0]
        
        # Find peaks in valid range
        min_lag = self.sample_rate // max_hz
        max_lag = self.sample_rate // min_hz
        
        if max_lag > len(autocorr):
            max_lag = len(autocorr) - 1
        if min_lag >= max_lag:
            return 0.0
        
        # Find the peak in the valid range
        lag = np.argmax(autocorr[min_lag:max_lag]) + min_lag
        
        # Convert lag to frequency
        if lag > 0:
            return float(self.sample_rate / lag)
        else:
            return 0.0

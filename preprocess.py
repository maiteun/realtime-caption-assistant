"""
Audio preprocessing module for Whisper STT.
Handles audio loading, normalization, and resampling.
"""

import numpy as np
import librosa
import soundfile as sf


def preprocess_audio(input_path: str, output_path: str, target_sr: int = 16000):
    """
    Preprocess audio file for Whisper transcription.
    
    Args:
        input_path (str): Path to input audio file
        output_path (str): Path to save preprocessed audio
        target_sr (int): Target sample rate (default: 16000 Hz for Whisper)
    
    Returns:
        None
    """
    try:
        # Load audio file
        # librosa automatically handles various audio formats
        audio, sr = librosa.load(input_path, sr=None, mono=True)
        
        # Resample if necessary
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        
        # Normalize audio to [-1, 1] range
        # Prevents clipping and ensures consistent levels
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        
        # Apply gentle high-pass filter to remove DC offset and low-frequency noise
        # Use a simple first-order high-pass filter
        audio = librosa.effects.preemphasis(audio)
        
        # Normalize again after pre-emphasis
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95  # Leave 5% headroom
        
        # Save preprocessed audio
        sf.write(output_path, audio, target_sr)
        
    except Exception as e:
        print(f"[preprocess] Error processing {input_path}: {e}")
        raise


def load_audio_simple(path: str, sr: int = 16000) -> np.ndarray:
    """
    Simple audio loading function compatible with Whisper.
    
    Args:
        path (str): Path to audio file
        sr (int): Target sample rate
    
    Returns:
        np.ndarray: Audio data
    """
    audio, _ = librosa.load(path, sr=sr, mono=True)
    return audio

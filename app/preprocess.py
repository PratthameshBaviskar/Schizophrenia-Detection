"""
EEG Signal Preprocessing Module
Handles EEG data loading, preprocessing, and feature extraction
Supports both CSV and EDF formats
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import fft, fftfreq
import os

class EEGPreprocessor:
    """
    Preprocesses EEG data and extracts frequency band features
    """
    def __init__(self, sampling_rate=256):
        """
        Initialize preprocessor with sampling rate
        
        Args:
            sampling_rate: EEG sampling rate in Hz (default: 256 Hz)
        """
        self.sampling_rate = sampling_rate
        
        # Define EEG frequency bands (Hz)
        self.bands = {
            'Delta': (0.5, 4),
            'Theta': (4, 8),
            'Alpha': (8, 13),
            'Beta': (13, 30),
            'Gamma': (30, 50)
        }
    
    def load_csv(self, filepath):
        """
        Load EEG data from CSV file
        Expects columns: timestamp, channel1, channel2, ... or just signal values
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            numpy array of EEG signals
        """
        try:
            df = pd.read_csv(filepath)
            # If first column is timestamp/index, skip it
            if df.columns[0].lower() in ['timestamp', 'time', 'index']:
                data = df.iloc[:, 1:].values
            else:
                data = df.values
            # If single column, treat as single channel
            if len(data.shape) == 1:
                data = data.reshape(-1, 1)
            return data
        except Exception as e:
            raise ValueError(f"Error loading CSV file: {str(e)}")
    
    def load_edf(self, filepath):
        """
        Load EEG data from EDF file using MNE
        
        Args:
            filepath: Path to EDF file
            
        Returns:
            numpy array of EEG signals
        """
        try:
            import mne
            raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
            data = raw.get_data().T  # Transpose to (samples, channels)
            self.sampling_rate = int(raw.info['sfreq'])
            return data
        except ImportError:
            raise ImportError("MNE library required for EDF files. Install with: pip install mne")
        except Exception as e:
            raise ValueError(f"Error loading EDF file: {str(e)}")
    
    def load_file(self, filepath):
        """
        Auto-detect and load EEG file (CSV or EDF)
        
        Args:
            filepath: Path to EEG file
            
        Returns:
            numpy array of EEG signals
        """
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.csv':
            return self.load_csv(filepath)
        elif ext in ['.edf', '.bdf']:
            return self.load_edf(filepath)
        else:
            raise ValueError(f"Unsupported file format: {ext}. Use .csv or .edf")
    
    def bandpass_filter(self, data, lowcut, highcut, order=4):
        """
        Apply bandpass filter to EEG signal
        
        Args:
            data: Input signal
            lowcut: Low frequency cutoff (Hz)
            highcut: High frequency cutoff (Hz)
            order: Filter order
            
        Returns:
            Filtered signal
        """
        nyquist = 0.5 * self.sampling_rate
        low = lowcut / nyquist
        high = highcut / nyquist

        # Validation step for digital filter
        if not (0 < low < high < 1):
            raise ValueError(
                f"Invalid filter critical frequencies: low={low} high={high}. "
                + "Digital filter critical frequencies must satisfy 0 < low < high < 1. "
                + f"Inputs were lowcut={lowcut}, highcut={highcut}, sampling_rate={self.sampling_rate}"
            )
        b, a = signal.butter(order, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, data, axis=0)
        return filtered
    
    def compute_power_spectrum(self, data):
        """
        Compute power spectrum using FFT
        
        Args:
            data: Input signal (single channel)
            
        Returns:
            frequencies, power values
        """
        # Use first 2048 samples or all if less
        n_samples = min(2048, len(data))
        signal_segment = data[:n_samples]
        # Compute FFT
        fft_vals = fft(signal_segment)
        fft_freq = fftfreq(n_samples, 1/self.sampling_rate)
        # Get positive frequencies only
        pos_mask = fft_freq >= 0
        freqs = fft_freq[pos_mask]
        power = np.abs(fft_vals[pos_mask]) ** 2
        return freqs, power
    
    def extract_band_power(self, data):
        """
        Extract power in each frequency band
        
        Args:
            data: Input signal (single or multi-channel)
            
        Returns:
            Dictionary with power in each frequency band
        """
        # Use first channel if multi-channel
        if len(data.shape) > 1:
            signal_data = data[:, 0]
        else:
            signal_data = data
        band_powers = {}
        for band_name, (low, high) in self.bands.items():
            # Filter signal to band
            filtered = self.bandpass_filter(signal_data, low, high)
            # Compute power as variance
            power = np.var(filtered)
            band_powers[band_name] = float(power)
        return band_powers
    
    def preprocess(self, filepath):
        """
        Complete preprocessing pipeline
        
        Args:
            filepath: Path to EEG file
            
        Returns:
            Dictionary containing:
                - raw_data: Original EEG data
                - band_powers: Power in each frequency band
                - frequencies: Frequency values for spectrum
                - power_spectrum: Power spectrum values
                - duration: Recording duration in seconds
                - n_channels: Number of channels
        """
        # Load data
        data = self.load_file(filepath)
        # Extract features
        band_powers = self.extract_band_power(data)
        # Compute power spectrum
        if len(data.shape) > 1:
            signal_data = data[:, 0]  # Use first channel
        else:
            signal_data = data
        freqs, power = self.compute_power_spectrum(signal_data)
        # Calculate statistics
        duration = len(data) / self.sampling_rate
        n_channels = data.shape[1] if len(data.shape) > 1 else 1
        # Prepare time axis for plotting (first 10 seconds or all data)
        plot_samples = min(int(10 * self.sampling_rate), len(data))
        time_axis = np.arange(plot_samples) / self.sampling_rate
        plot_data = signal_data[:plot_samples]
        return {
            'raw_data': data,
            'plot_time': time_axis,
            'plot_signal': plot_data,
            'band_powers': band_powers,
            'frequencies': freqs,
            'power_spectrum': power,
            'duration': duration,
            'n_channels': n_channels,
            'sampling_rate': self.sampling_rate
        }

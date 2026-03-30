import mne
import numpy as np

def load_and_clean_eeg(filepath):
    # Load the raw EEG file
    raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
    
    # Filter the signal — remove noise outside seizure-relevant frequencies
    # 0.5 Hz removes slow drift, 40 Hz removes muscle noise
    raw.filter(0.5, 40.0, fir_window='hamming', verbose=False)
    
    # Get the data as a numpy array
    # Shape will be (n_channels, n_timepoints)
    data, times = raw[:]
    
    print(f"Loaded: {filepath}")
    print(f"Shape: {data.shape}")
    print(f"Duration: {times[-1]:.1f} seconds")
    print(f"Sample rate: {raw.info['sfreq']} Hz")
    
    return data, times, raw.info['sfreq']

# Test it on our first file
data, times, sfreq = load_and_clean_eeg('chb01_01.edf')
print("\nPreprocessing complete!")
print(f"Data range: {data.min():.4f} to {data.max():.4f}")
def make_windows(data, sfreq, window_sec=5, stride_sec=1):
    window_size = int(window_sec * sfreq)  # 5 x 256 = 1280 datapoints
    stride = int(stride_sec * sfreq)        # 1 x 256 = 256 datapoints
    windows = []

    for start in range(0, data.shape[1] - window_size, stride):
        window = data[:, start:start + window_size]
        windows.append(window)

    return np.array(windows)

windows = make_windows(data, sfreq)
print(f"\nTotal windows created: {len(windows)}")
print(f"Each window shape: {windows[0].shape}")
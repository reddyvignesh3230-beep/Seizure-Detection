import numpy as np
from preprocess import load_and_clean_eeg, make_windows

# All files with their seizure timestamps from summary
seizure_files = [
    {
        'file': 'chb01_03.edf',
        'seizure_start': 2996,
        'seizure_end': 3036
    },
    {
        'file': 'chb01_15.edf',
        'seizure_start': 1732,
        'seizure_end': 1772
    },
    {
        'file': 'chb01_16.edf',
        'seizure_start': 1015,
        'seizure_end': 1066
    }
]

all_windows = []
all_labels = []

window_sec = 5
stride_sec = 1

for entry in seizure_files:
    print(f"\nProcessing {entry['file']}...")
    data, times, sfreq = load_and_clean_eeg(entry['file'])
    windows = make_windows(data, sfreq)
    
    labels = []
    for i, start in enumerate(range(0, data.shape[1] - int(window_sec * sfreq), int(stride_sec * sfreq))):
        window_start_sec = start / sfreq
        window_end_sec = window_start_sec + window_sec
        
        if window_end_sec >= entry['seizure_start'] and window_start_sec <= entry['seizure_end']:
            labels.append(1)
        else:
            labels.append(0)
    
    all_windows.append(windows)
    all_labels.append(np.array(labels))

# Combine all files
all_windows = np.concatenate(all_windows, axis=0)
all_labels = np.concatenate(all_labels, axis=0)

print(f"\nTotal windows: {len(all_labels)}")
print(f"Normal windows: {(all_labels == 0).sum()}")
print(f"Seizure windows: {(all_labels == 1).sum()}")

np.save('windows.npy', all_windows)
np.save('labels.npy', all_labels)
print("\nSaved windows.npy and labels.npy!")
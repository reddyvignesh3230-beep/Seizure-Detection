import mne
import matplotlib.pyplot as plt

raw = mne.io.read_raw_edf('chb01_01.edf', preload=True, verbose=False)

print(f"Number of channels: {len(raw.ch_names)}")
print(f"Sampling frequency: {raw.info['sfreq']} Hz")
print(f"Duration: {raw.times[-1]:.1f} seconds")

raw.plot(duration=10, n_channels=10, title="Patient 1 EEG Recording")
plt.show()
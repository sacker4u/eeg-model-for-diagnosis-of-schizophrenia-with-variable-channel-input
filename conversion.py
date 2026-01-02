"""
conversion.py

./healthyothereea
    file1.eea
    ...
./healthyotheredf
    will be filled by program, but folder must exist beforehand

./unhealthyothereea
    file1.eea
    ...

./unhealthyotheredf
    will be filled by program, but folder must exist beforehand
"""

import numpy as np
import mne
import os

# Config
n_channels = 16
samples_per_channel = 7680 # b/c 7680 samples/channel
sfreq = 128 # 128 hz
ch_names = ["F7", "F3", "F4", "F8", "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]

def convert(input_file, target_file_and_path):
    # convert file into array 
    with open(input_file, "r") as f:
        flat_data = [float(line.strip()) for line in f]
    flat_data = np.array(flat_data)

    expected_length = n_channels * samples_per_channel # 7680 * 16
    if len(flat_data) != expected_length:
        print("Wrong length!!")

    # convert into format (16, 7680)
    data = flat_data.reshape((n_channels, samples_per_channel))

    # normalize (b/c it has a lot of outliers for some reason and they throw errors; to avoid errors; i dont think this is the best solution)

    for i in range(data.shape[0]):
        #data[i] = (data[i] - np.min(data[i])) / (np.max(data[i]) - np.min(data[i]))
        data[i] = (data[i]) / (np.max(data[i]) - np.min(data[i]))
        
    # define channel names and types (all eeg)
    ch_types = ['eeg'] * n_channels

    # will be appended to raw
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)

    # create raw array to convert to file later
    raw = mne.io.RawArray(data, info)

    # convert to file
    raw.export(target_file_and_path, fmt='edf', overwrite=True)

for i in os.listdir("./healthyothereea"):
    if i.endswith(".eea"):
        convert(f"./healthyothereea/{i}", f"./healthyotheredf/{i[:-4]}.edf")

for i in os.listdir("./unhealthyothereea"):
    if i.endswith(".eea"):
        convert(f"./unhealthyothereea/{i}", f"./unhealthyotheredf/{i[:-4]}.edf")

#convert("./input.eea", "./output.edf")
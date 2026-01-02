# load and preprocess raw EEG data from EDF files for schizophrenia detection
import mne
import numpy as np
from sklearn import preprocessing
from os.path import exists, join
from glob import glob
import os

# configuration
file_name = ['h', 's']
h_num = 15
s_num = 15
iir_params = {'order': 2, 'ftype': 'butter'}

mne.set_log_level('WARNING')


# dataset base path (relative)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
print(BASE_DIR)
DATASET_DIR = os.path.join(BASE_DIR, 'Dataset')

# all files will be resampled to 128 hz
TARGET_SFREQ = 128

#basically just removse unwanted channels and selects the required channels in order and fills missing channels with zeros
def select_channel(raw, selected_channel=None):
    if selected_channel is None:
        selected_channel = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8',
                            'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3',
                            'Pz', 'P4', 'T6', 'O1', 'O2']

    n_times = raw.n_times
    data_out = np.zeros((len(selected_channel), n_times), dtype=float)
    for idx, ch in enumerate(selected_channel):
        if ch in raw.ch_names:
            # get_data expects picks=channel name or index
            data_out[idx, :] = raw.get_data(picks=[ch])[0]
        else:
            # leave zeros (channel not present)
            # could log or print missing channels if needed
            pass

    return data_out

# split into chunks
def division(new_raw, label, samp_freq=TARGET_SFREQ, recording_time=10):
    trail_length = int(samp_freq * recording_time)   # samples per chunk

    trail_length_shape = np.shape(new_raw)[1]
    total_chunks = trail_length_shape // trail_length
    if total_chunks == 0:
        return []

    new_raw = new_raw[:, 0:total_chunks * trail_length]
    chunks_raw = np.split(new_raw, total_chunks, axis=1)
    features = []
    for chunk in chunks_raw:
        features.append((chunk, label))
    return features


# resample data to target sampling frequency
def resample_data(raw, target_sfreq=TARGET_SFREQ):
    if raw.info['sfreq'] == target_sfreq:
        return raw
    # create a copy to avoid modifying original
    raw_res = raw.copy()
    raw_res.resample(target_sfreq, npad='auto')
    return raw_res

class_1 = []
class_2 = []

# helper to process a single file path and return chunks
def process_file(file_path, label):
    try:
        raw = mne.io.read_raw_edf(file_path, eog=None, preload=True, verbose=0, misc=None, stim_channel='auto', exclude=())
    except Exception as e:
        print(f"Failed to read {file_path}: {e}")
        return []

    # keep only EEG channels
    raw.pick_types(eeg=True)

    # resample to TARGET_SFREQ for consistency
    raw = resample_data(raw, TARGET_SFREQ)

    # filter
    raw.filter(l_freq=0.5, h_freq=50, method='iir', iir_params=iir_params)

    new_raw = select_channel(raw)
    chunks = division(new_raw, label=label)
    return chunks


# Process original Dataset h/s files (keeps previous naming convention)
for names in file_name:
    if names == 'h':
        for i in range(1, h_num):
            fname = f'h0{i}.edf' if i < 10 else f'h{i}.edf'
            path = os.path.join(DATASET_DIR, fname)
            if exists(path):
                class_1 += [process_file(path, label=0)]
    if names == 's':
        for i in range(1, s_num):
            fname = f's0{i}.edf' if i < 10 else f's{i}.edf'
            path = os.path.join(DATASET_DIR, fname)
            if exists(path):
                class_2 += [process_file(path, label=1)]

# Also include the russian/ dataset: norm -> healthy (label 0), sch -> schizophrenic (label 1)
RUSSIAN_NORM_DIR = os.path.join(DATASET_DIR, 'russian', 'norm')
RUSSIAN_SCH_DIR = os.path.join(DATASET_DIR, 'russian', 'sch')

count = 0
if os.path.isdir(RUSSIAN_SCH_DIR):
    for fp in glob(join(RUSSIAN_SCH_DIR, '**', '*.edf'), recursive=True):
        count += 1
        a = process_file(fp, label=1)
        print(f"{os.path.basename(fp)} -> chunks: {len(a)}")
        class_2 += [a]
        print("Total schizophrenia files processed:", count)

count = 0
if os.path.isdir(RUSSIAN_NORM_DIR):
    for fp in glob(join(RUSSIAN_NORM_DIR, '**', '*.edf'), recursive=True):
        a = process_file(fp, label=0)
        print(f"{os.path.basename(fp)} -> chunks: {len(a)}")
        class_1 += [a]
        count += 1
        print("Total healthy files processed:", count)

import pickle

# save outputs to Training_Models/Best_Model_Saved relative to repo
OUT_DIR = os.path.join(BASE_DIR, 'Training_Models', 'Best_Model_Saved')
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(OUT_DIR, 'Raw_Healthy.pkl'), 'wb') as f:
    pickle.dump(class_1, f)

with open(os.path.join(OUT_DIR, 'Raw_Schizophrenia.pkl'), 'wb') as f:
    pickle.dump(class_2, f)
#CHANGE THE FILE PATHS OF FILEPATH1 AND 2 BEFORE RUNNING THE CODE


import os
import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler,StandardScaler
import tensorflow as tf
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input,Dropout,LSTM, Masking, Layer
from tensorflow.keras import Model
from tensorflow.keras.optimizers import Adam

RANDOM_STATE = 42
os.environ['PYTHONHASHSEED'] = str(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
tf.config.experimental.enable_op_determinism()

import pickle
from tensorflow.keras.layers import LayerNormalization, MultiHeadAttention, GlobalAveragePooling1D, Add
# Specify the path to picle files
file_path1 = 'C:\\Users\\subha\\OneDrive\\Desktop\\Classification-Of-schizophrenia-EEG-dataset-Using-Deep-Learning\\Training_Models\\Best_Model_Saved\\Raw_Healthy.pkl'
file_path2 = 'C:\\Users\\subha\\OneDrive\\Desktop\\Classification-Of-schizophrenia-EEG-dataset-Using-Deep-Learning\\Training_Models\\Best_Model_Saved\\Raw_Schizophrenia.pkl'
with open(file_path1, 'rb') as f:
    # Load the contents of the pickle file
    data_1 = pickle.load(f)
with open(file_path2, 'rb') as f:
    # Load the contents of the pickle file
    data_2 = pickle.load(f)

def zscorescale(channel_data):
    channel_reshaped = np.reshape(channel_data, (19, -1)) # CHANGE LATER DEPENDING ON CHANNEL
    
    # new code
    mean_vals = np.mean(channel_reshaped, axis=1, keepdims=True)
    std_vals = np.std(channel_reshaped, axis=1, keepdims=True) + 1e-8
    scaled_channel = (channel_reshaped - mean_vals) / std_vals

    scaled_channel = np.reshape(scaled_channel, channel_data.shape)
    return scaled_channel

combined_data = data_1 + data_2
# np.random.shuffle(combined_data)
rng = np.random.RandomState(RANDOM_STATE)
rng.shuffle(combined_data)
X_list = [data[0] for data in combined_data]
y = np.array([data[1] for data in combined_data])

# ensure each chunk has correct shape, pad/trim time dimension
def normalize_chunks(chunks, expected_channels=19):
    fixed = []
    lengths = []
    for c in chunks:
        if not isinstance(c, np.ndarray):
            c = np.array(c)
        if c.ndim != 2:
            raise ValueError(f"Unexpected chunk ndim {c.ndim}")
        # if channels are along axis 1 (time, channels), transpose
        if c.shape[0] != expected_channels and c.shape[1] == expected_channels:
            c = c.T
        # now expect c.shape[0] == expected_channels
        if c.shape[0] != expected_channels:
            # if still not, try to pad or truncate channels
            if c.shape[0] < expected_channels:
                pad = np.zeros((expected_channels - c.shape[0], c.shape[1]), dtype=c.dtype)
                c = np.vstack([c, pad])
            else:
                c = c[:expected_channels, :]
        fixed.append(c)
        lengths.append(c.shape[1])

    # pick the most common length
    from collections import Counter
    most_common_len = Counter(lengths).most_common(1)[0][0]

    # pad/trim to most_common_len
    normed = []
    for c in fixed:
        L = c.shape[1]
        if L == most_common_len:
            normed.append(c)
        elif L > most_common_len:
            normed.append(c[:, :most_common_len])
        else:
            pad = np.zeros((expected_channels, most_common_len - L), dtype=c.dtype)
            normed.append(np.hstack([c, pad]))
    return normed


X = np.array(normalize_chunks(X_list, expected_channels=19))
data_1_normalized = np.array([zscorescale(chunk) for chunk in X])
data_1_normalized = np.reshape(data_1_normalized, (*data_1_normalized.shape, 1))

class ChannelDropout(Layer):
    def __init__(self, rate, **kwargs):
        super(ChannelDropout, self).__init__(**kwargs)
        self.rate = rate

    def call(self, inputs, training=None):
        if training:
            # inputs shape: (batch, channels, timepoints, 1)
            batch_size = tf.shape(inputs)[0]
            num_channels = tf.shape(inputs)[1]
            # Create dropout mask: shape (batch, channels, 1, 1)
            mask = tf.cast(tf.random.uniform((batch_size, num_channels, 1, 1)) > self.rate, inputs.dtype)
            return inputs * mask
        return inputs


# Split the data into training and testing sets
# X_train, X_test, y_train, y_test = train_test_split(data_1_normalized, y, test_size=0.3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(data_1_normalized, y, test_size=0.3, random_state=42)


_,a,b,c=X_train.shape
from tensorflow.keras.layers import Masking
inputs = Input(shape=(a,b,c))
x = ChannelDropout(0.8)(inputs) # CHANGE RATE HERE
x = Conv2D(10, (1,50) ,activation='relu')(x)
x = MaxPooling2D((1, 2),)(x)
x = Conv2D(16, (1,30) ,activation='relu')(x)
x = Conv2D(16, (2,1) ,activation='relu')(x)
x = MaxPooling2D((1, 4))(x)
x = Flatten()(x)
x = Dense(20, activation='relu')(x)
x = Dropout(0.5)(x)
outputs = Dense(1, activation='sigmoid')(x)
model = Model(inputs, outputs)
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])
model.summary()

history = model.fit(X_train, y_train, epochs=30, batch_size=64, validation_split=0.4)

# Evaluate the model on the test data
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy)
print("Test Loss:", loss)

accuracies = {}

rng = np.random.RandomState(RANDOM_STATE)
n_samples, n_channels, _, _ = X_test.shape
# x_test_vers = {}
for pct in range(0, 101, 10):  # 0,10,...,100
    drop = pct / 100.0
    keep = 1.0 - drop
    # mask per-sample, per-channel; shape (n_samples, n_channels, 1, 1)
    mask = (rng.rand(n_samples, n_channels, 1, 1) < keep).astype(X_test.dtype)
    masked = X_test * mask
    accuracies[str(pct)] = model.evaluate(masked, y_test, verbose=0)[1]
    # name = f"x_test_{pct:02d}"
    # globals()[name] = masked

print("Accuracies with varying channel dropout on test set:")
for pct in range(0, 101, 10):
    print(f"Dropout {pct}%: Accuracy = {accuracies[str(pct)]:.4f}")


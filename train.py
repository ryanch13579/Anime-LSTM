# accuracy: 0.9183 - loss: 0.3821
# accuracy: 0.9074 - loss: 0.4920

"""
train.py — loads the outputs of preprocess.py (single-file dataset +
mapping.json) and trains the LSTM. Run preprocess.py first, once; after
that, you can re-run just this file to retrain or tweak hyperparameters
without redoing MIDI filtering / music21 preprocessing every time.
"""

import json
import os

import numpy as np
from tensorflow import keras

# ============================================================
# GLOBALS — must match preprocess.py's paths
# ============================================================
usable_data = "./data/Training_Anime+LOFI_MIDI"
TRAINING_DATASET_PATH = usable_data
PREPROCESSED_DATASET_DIR = "preprocessed_dataset"
PREPROCESSED_DATASET_PATH = os.path.join(
    TRAINING_DATASET_PATH, PREPROCESSED_DATASET_DIR)

SINGLE_FILE_DATASET_NAME = "file_dataset.txt"
SINGLE_FILE_DATASET_PATH = os.path.join(
    PREPROCESSED_DATASET_PATH, SINGLE_FILE_DATASET_NAME)

MAPPING_NAME = "mapping.json"
MAPPING_PATH = os.path.join(PREPROCESSED_DATASET_PATH, MAPPING_NAME)

SEQUENCE_LENGTH = 144

# ============================================================
# Training hyperparameters
# ============================================================
LOSS = "sparse_categorical_crossentropy"
LEARNING_RATE = 0.001
NUM_UNITS = [256]   # 1 LSTM layer, could be more
EMBEDDING_DIM = 64
EPOCHS = 30
BATCH_SIZE = 128
STRIDE = 12         # take a training window every 12 steps (= 1 quarter note)
# 1 = every step (huge, ~12x more data), 12 = sensible default

# ============================================================
# Data loading (reads preprocess.py's output, doesn't regenerate it)
# ============================================================


def load(file_path):
    with open(file_path, "r") as fp:
        return fp.read()


def load_mapping(mapping_path):
    with open(mapping_path, "r") as fp:
        return json.load(fp)


def get_vocabulary_size(mapping_path):
    return len(load_mapping(mapping_path))


def convert_songs_to_int(songs):
    mappings = load_mapping(MAPPING_PATH)
    return np.array([mappings[symbol] for symbol in songs.split()], dtype=np.int32)


def gen_train_seq(sequence_len, stride=STRIDE):
    """Integer windows only — no one-hot here (the Embedding layer handles it)."""
    int_songs = convert_songs_to_int(load(SINGLE_FILE_DATASET_PATH))
    print(f"Total time steps in corpus: {len(int_songs):,}")

    windows = np.lib.stride_tricks.sliding_window_view(
        int_songs, sequence_len + 1)[::stride]
    windows = np.ascontiguousarray(windows)   # copy only the strided subset

    inputs = windows[:, :-1]
    targets = windows[:, -1]
    return inputs, targets

# ============================================================
# Model
# ============================================================


def build_model(output_units, num_units, loss, learning_rate):
    inp = keras.layers.Input(shape=(None,), dtype="int32")
    x = keras.layers.Embedding(output_units, EMBEDDING_DIM)(inp)
    x = keras.layers.LSTM(num_units[0])(x)
    x = keras.layers.Dropout(0.2)(x)

    output = keras.layers.Dense(output_units, activation="softmax")(x)

    model = keras.Model(inp, output)
    model.compile(
        loss=loss,
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["accuracy"],
    )
    model.summary()
    return model


def train(output_units, num_units=NUM_UNITS, loss_function=LOSS, learning_rate=LEARNING_RATE):
    inputs, targets = gen_train_seq(SEQUENCE_LENGTH)
    print(f"Training windows: {inputs.shape[0]:,}  shape: {inputs.shape}  "
          f"memory: {inputs.nbytes / 1e6:.0f} MB")

    model = build_model(output_units, num_units, loss_function, learning_rate)

    checkpoint = keras.callbacks.ModelCheckpoint(
        "model_best.keras", monitor="loss", save_best_only=True
    )
    backup = keras.callbacks.BackupAndRestore(
        backup_dir="./training_backup", delete_checkpoint=False
    )
    model.fit(inputs, targets, epochs=EPOCHS,
              batch_size=BATCH_SIZE, callbacks=[checkpoint, backup])

    model.save("model.keras")
    return model


# ============================================================
# Run
# ============================================================
if __name__ == "__main__":
    if not os.path.exists(MAPPING_PATH) or not os.path.exists(SINGLE_FILE_DATASET_PATH):
        raise FileNotFoundError(
            "Preprocessing outputs not found. Run preprocess.py first — "
            f"expected {MAPPING_PATH} and {SINGLE_FILE_DATASET_PATH}."
        )

    vocab_size = get_vocabulary_size(MAPPING_PATH)
    print(f"Vocabulary size (from mapping.json): {vocab_size}")

    train(output_units=vocab_size)

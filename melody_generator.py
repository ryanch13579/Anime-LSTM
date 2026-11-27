import json

import tensorflow.keras as keras

from pre_process import MAPPING_PATH, SEQUENCE_LENGTH


class MelodyGenerator:

    def __init__(self, model_path="training_backup/latest.weights.h5"):

        self.model_path = model_path
        self.model = keras.models.load_model(model_path)

        with open(MAPPING_PATH, "r") as fp:
            self._mappings = json.load(fp)

        self._start_symbols = ["/"] * SEQUENCE_LENGTH

    def generate_melody(self, seed, num_steps, max_seq_length, temperature):

        # Create seed with start symbols
        seed = seed.split()
        melody = seed
        seed = self._start_symbols + seed

        # Map seed to integers
        seed = [self._mappings[symbol] for symbol in seed]

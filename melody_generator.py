import json

import numpy as np
import tensorflow.keras as keras

from pre_process import MAPPING_PATH, SEQUENCE_LENGTH


class MelodyGenerator:

    def __init__(self, model_path="model.keras"):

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

        for _ in range(num_steps):

            # limit the seed to max seq len
            seed = seed[-max_seq_length:]

            # model has an Embedding layer, so feed integer ids directly
            seed_batch = np.array(seed, dtype=np.int32)[np.newaxis, ...]

            # make prediction (direct call is much faster than predict() per step)
            prob = self.model(seed_batch, training=False).numpy()[0]

            output_int = self._sample_with_temp(prob, temperature)

            # update seed
            seed.append(output_int)

            # map int to our encoding
            output_symbol = [
                k for k, v in self._mappings.items() if v == output_int][0]

            # check whether at end of melody
            if output_symbol == "/":
                break

            # update melody
            melody.append(output_symbol)

        return melody

    def _sample_with_temp(self, prob, temparature):
        predictions = np.log(prob) / temparature
        prob = np.exp(predictions) / np.sum(np.exp(predictions))

        choices = range(len(prob))
        index = np.random.choice(choices, p=prob)

        return index


if __name__ == "__main__":
    mg = MelodyGenerator()
    seed = "88 _ _ r _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ r _ _ 84 _ _ 81 _ _ r _ _ 79 _ _ 84 _ _ r _ _ 79 _ _ r _ _ 76 _ _ r _ _ 76 "
    melody = mg.generate_melody(seed, 500, SEQUENCE_LENGTH, 0.7)
    print(melody)

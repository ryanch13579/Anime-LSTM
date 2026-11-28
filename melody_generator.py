import json

import music21 as m21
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
        prob = np.asarray(prob, dytype=np.float64)
        logits = np.log(prob + 1e-10) / temparature
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        index = np.random.choice(len(p), p=prob)
        return index

    def save_melody(self, melody, step_duration=1/12, format="midi", file_name="mel.midi"):

        # Create a music21 stream
        stream = m21.stream.Stream()
        stream.append(m21.tempo.MetronomeMark(number=70))

        # Parse all symbols in melody and create note/rest objects
        start_symbol = None
        step_counter = 1

        for i, symbol in enumerate(melody):

            # handle case in which we have a note/rest
            if symbol != "_" or i + 1 == len(melody):

                # ensure we are dealing with note/rest beyond the first 1
                if start_symbol is not None:

                    quarter_length_duration = step_duration * step_counter  # 0.25 * 4 = 1

                    # handle rest
                    if start_symbol == "r":
                        m21_event = m21.note.Rest(
                            quarterLength=quarter_length_duration)

                    # handle note
                    else:
                        m21_event = m21.note.Note(
                            int(start_symbol), quarterLength=quarter_length_duration)

                    stream.append(m21_event)

                    # reset step counter
                    step_counter = 1

                start_symbol = symbol

            # handle case in which we have a prolongation sign "_"
            else:
                step_counter += 1

        # Write m21 stream to midi file
        stream.write(format, file_name)


if __name__ == "__main__":
    mg = MelodyGenerator()
    melody = mg.generate_melody("", 500, SEQUENCE_LENGTH, 0.8)
    print(melody)
    mg.save_melody(melody)

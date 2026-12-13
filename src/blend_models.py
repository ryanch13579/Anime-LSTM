# -*- coding: utf-8 -*-
"""
blend_models.py - mixes two models of the SAME shape by averaging their weights.
Works well when both were fine-tuned from the same starting model (yours were).

    python blend_models.py model_best.keras model_lofi_best.keras 0.5 model_blend50.keras

alpha 0.0 = all first model, 1.0 = all second model. Try 0.3, 0.5, 0.7 and listen.
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    a_path, b_path, alpha, out = sys.argv[1], sys.argv[2], float(
        sys.argv[3]), sys.argv[4]
    from tensorflow import keras
    a, b = keras.models.load_model(a_path), keras.models.load_model(b_path)
    wa, wb = a.get_weights(), b.get_weights()
    if [w.shape for w in wa] != [w.shape for w in wb]:
        sys.exit("The two models have different shapes and cannot be blended.")
    a.set_weights([(1 - alpha) * x + alpha * y for x, y in zip(wa, wb)])
    a.save(out)
    print(f"Saved {out}: {1 - alpha:.0%} {a_path} + {alpha:.0%} {b_path}")


if __name__ == "__main__":
    main()

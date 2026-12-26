import numpy as np

from lut_predictor.inference_cache import (
    NeuralInferenceCache,
    inference_cache_key,
)
from lut_predictor.lut import identity_lut


def _key(ref, tgt, checkpoint="a" * 64, preprocessing=None):
    return inference_cache_key(
        checkpoint_sha256=checkpoint,
        architecture="DualEncoderLUT",
        architecture_version="1",
        reference_rgb=ref,
        target_rgb=tgt,
        preprocessing=preprocessing,
        lut_size=17,
    )


def test_neural_cache_reuses_same_inputs_and_checkpoint():
    ref = np.zeros((4, 4, 3), dtype=np.float32)
    tgt = np.ones((4, 4, 3), dtype=np.float32)
    key = _key(ref, tgt)
    cache = NeuralInferenceCache()
    calls = []
    first = cache.get_or_compute(key, lambda: calls.append(1) or identity_lut(17))
    second = cache.get_or_compute(key, lambda: calls.append(2) or identity_lut(17))
    assert first is second
    assert calls == [1]
    assert cache.hits == 1 and cache.misses == 1


def test_neural_cache_key_separates_inputs_models_and_preprocessing():
    ref = np.zeros((4, 4, 3), dtype=np.float32)
    tgt = np.ones((4, 4, 3), dtype=np.float32)
    baseline = _key(ref, tgt)
    changed_input = _key(ref + 0.1, tgt)
    changed_model = _key(ref, tgt, checkpoint="b" * 64)
    changed_preprocess = _key(ref, tgt, preprocessing={"resize": "bilinear"})
    assert len({baseline, changed_input, changed_model, changed_preprocess}) == 4


def test_neural_cache_is_bounded_and_validates_value():
    cache = NeuralInferenceCache(max_entries=1)
    first = _key(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)))
    second = _key(np.ones((2, 2, 3)), np.zeros((2, 2, 3)))
    cache.get_or_compute(first, lambda: identity_lut(17))
    held = cache.get_or_compute(second, lambda: identity_lut(17))
    assert cache.entries == 1
    assert held.size == 17

"""Regression for #15. Set PARADEE_MODEL_DIR to the v1.3 INT8 directory."""
import os
from pathlib import Path
import unittest

import numpy as np
import onnxruntime as ort

from paradee import Paradee, SAMPLE_RATE

MODEL_DIR = Path(os.environ.get("PARADEE_MODEL_DIR", "training/hf/paradee-1.3"))
MODEL = MODEL_DIR / "paradee_int8.onnx"
CONFIG = MODEL_DIR / "config.json"
# Fixed phonemes for the paragraph ending in "then say goodbye" in #15.
PHONES = (
    'ˌI sˈi mI fɹˈɛnd ˈɛmə ænd sˈA, “jˌʊɹ ˈɛmə”, ænd ðə wˈʊmən nˈɛkst tə hɜɹ sˈɛz, “hˈI'
    ', ˌIm lˈisə”, ðˈɛn pˈYnts əkɹˈɔs ðə ɹˈum ænd sˈɛz, “hˌiz ðə bˈY”, sˌO ˌI ˈæsk hˌɪm'
    ', “ˌænd wˌɛɹ dˈu ju lˈɪv nˈW”, lˈɪsᵊn tə hɪz ˈænsəɹ, ænd tˈɛl hˌɪm, “sˈA ɪt bˈæk t'
    'ə mˌi, ðˈɛn sˈA ɡˌʊdbˈI.”'
)


class ReleaseTest(unittest.TestCase):
    def test_incompatible_model(self):
        with self.assertRaisesRegex(ValueError, "1.3 INT8"):
            Paradee(quantized=False, smooth_releases=True)

    @unittest.skipUnless(MODEL.is_file() and CONFIG.is_file(), "Local v1.3 INT8 model required")
    def test_final_vowel(self):
        def render(enabled, seed):
            ort.set_seed(seed)
            tts = Paradee(model_path=MODEL, config_path=CONFIG, smooth_releases=enabled)
            return tts._run(PHONES, 1.0, "af_heart")

        # ORT 1.32 seeds the noise source by node index. Offset the 54 new
        # nodes before it to compare the same realization of the noise.
        stock, before = render(False, 42)
        smooth, after = render(True, 42 - 54)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(stock.shape, smooth.shape)
        self.assertEqual(len(smooth), 383400)
        self.assertTrue(np.isfinite(smooth).all())

        def change_db(start, end):
            span = slice(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE))
            return 10 * np.log10(np.mean(smooth[span]**2) / np.mean(stock[span]**2))

        # Reduce the pulse and retain the quieter vowel decay that follows.
        self.assertLess(change_db(15.3125, 15.325), -5)
        self.assertLess(abs(change_db(15.3375, 15.4375)), 3)

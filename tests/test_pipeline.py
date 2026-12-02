"""
test_pipeline.py — Unit & Integration Tests for Cat vs Dog Classifier
======================================================================
Interview mein interviewer aksar poochte hain:
"Did you write tests for your ML pipeline?"
Yeh file demonstrate karti hai ki humne model input/output shapes,
preprocessing invariants, aur inference contract test kiye hain.

Run command:
  python -m unittest tests/test_pipeline.py
"""

import unittest
import numpy as np
import tensorflow as tf

from src.model import build_cnn, compile_model, IMG_SIZE, CLASS_NAMES
from src.data_loader import preprocess_image


class TestCNNArchitecture(unittest.TestCase):
    """CNN model structure aur compilation tests."""

    @classmethod
    def setUpClass(cls):
        cls.model = build_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3))
        cls.model = compile_model(cls.model)

    def test_input_shape(self):
        """Model input shape (None, 150, 150, 3) hona chahiye."""
        self.assertEqual(self.model.input_shape, (None, IMG_SIZE, IMG_SIZE, 3))

    def test_output_shape(self):
        """Binary classification output shape (None, 1) hona chahiye."""
        self.assertEqual(self.model.output_shape, (None, 1))

    def test_trainable_parameters(self):
        """MobileNetV2 transfer learning model should have ~2.58M parameters."""
        params = self.model.count_params()
        self.assertGreater(params, 2_000_000)
        self.assertLess(params, 4_000_000)

    def test_forward_pass_dummy(self):
        """Dummy batch se forward pass predict correctly chalna chahiye."""
        dummy_input = np.random.uniform(0.0, 1.0, size=(2, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32)
        preds = self.model.predict(dummy_input, verbose=0)
        self.assertEqual(preds.shape, (2, 1))
        # Sigmoid output must be between 0 and 1
        self.assertTrue(np.all(preds >= 0.0) and np.all(preds <= 1.0))


class TestPreprocessing(unittest.TestCase):
    """Image preprocessing pipeline tests."""

    def test_preprocess_resizing_and_normalization(self):
        """Arbitrary sized image resize hokar [0, 1] normalized honi chahiye."""
        raw_image = tf.random.uniform((300, 400, 3), minval=0, maxval=256, dtype=tf.int32)
        raw_label = tf.constant(1)

        processed_img, processed_label = preprocess_image(raw_image, raw_label, augment=False)

        # Check shape
        self.assertEqual(processed_img.shape, (IMG_SIZE, IMG_SIZE, 3))
        # Check normalization bounds [0.0, 1.0]
        self.assertGreaterEqual(float(tf.reduce_min(processed_img)), 0.0)
        self.assertLessEqual(float(tf.reduce_max(processed_img)), 1.0)
        # Check label is float32
        self.assertEqual(processed_label.dtype, tf.float32)


class TestClassContract(unittest.TestCase):
    """Class index and mapping tests."""

    def test_class_names(self):
        """Class 0 = Cat, Class 1 = Dog."""
        self.assertEqual(CLASS_NAMES[0], "Cat")
        self.assertEqual(CLASS_NAMES[1], "Dog")
        self.assertEqual(len(CLASS_NAMES), 2)


if __name__ == "__main__":
    unittest.main()

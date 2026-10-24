import os
import unittest
import numpy as np
from PIL import Image

from src.predict import load_model_for_inference, predict_image, preprocess_for_inference, IMG_SIZE


class TestArbitraryImageSizes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model_for_inference()

    def test_various_resolutions_and_color_modes(self):
        cases = [
            ("Tiny 32x32 RGB", Image.new("RGB", (32, 32), (200, 100, 50))),
            ("Large 2400x1600 RGB", Image.new("RGB", (2400, 1600), (50, 150, 200))),
            ("Grayscale L 300x300", Image.new("L", (300, 300), 128)),
            ("Transparent RGBA 600x400", Image.new("RGBA", (600, 400), (100, 200, 100, 255))),
            ("Tall Portrait 400x1200 RGB", Image.new("RGB", (400, 1200), (180, 120, 90))),
            ("Wide Banner 1920x300 RGB", Image.new("RGB", (1920, 300), (220, 180, 140))),
        ]

        for name, img in cases:
            with self.subTest(name=name):
                # Test preprocessing directly
                arr, pil_out = preprocess_for_inference(img)
                self.assertEqual(arr.shape, (1, IMG_SIZE, IMG_SIZE, 3))
                self.assertEqual(arr.dtype, np.float32)
                self.assertTrue(np.all(arr >= 0.0) and np.all(arr <= 1.0))

                # Test prediction
                res = predict_image(self.model, img)
                self.assertIn(res["class_name"], ["Cat", "Dog"])
                self.assertGreaterEqual(res["confidence"], 0.5)
                self.assertLessEqual(res["confidence"], 1.0)


if __name__ == "__main__":
    unittest.main()

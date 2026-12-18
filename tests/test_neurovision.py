import io
import re
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from front.api import create_app
from front.model import (
    INPUT_SIZE,
    create_visualizations,
    evaluate_mask,
    open_supported_image,
    predict,
)


class FixedProbabilityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.zeros(1))

    def forward(self, image):
        probabilities = torch.full(
            (1, 1, INPUT_SIZE[0], INPUT_SIZE[1]),
            0.1,
            device=image.device,
        )
        probabilities[:, :, 80:100, 110:130] = 0.9
        return probabilities


def png_upload(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


class NeuroVisionTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (256, 256), (80, 90, 100))
        self.model = FixedProbabilityModel()
        self.client = create_app(model_override=self.model).test_client()

    def test_supported_image_and_prediction_preserve_model_shape(self):
        image = open_supported_image(png_upload(self.image))
        probabilities = predict(self.model, image, torch.device("cpu"))

        self.assertEqual(image.size, (256, 256))
        self.assertEqual(probabilities.shape, (256, 256))
        self.assertTrue(np.allclose(probabilities[90, 120], 0.9))
        self.assertTrue(np.allclose(probabilities[20, 20], 0.1))

    def test_ground_truth_metrics_and_visualization_alignment(self):
        probabilities = np.full((256, 256), 0.1, dtype=np.float32)
        probabilities[80:100, 110:130] = 0.9
        truth = Image.new("L", (256, 256), 0)
        truth_array = np.asarray(truth).copy()
        truth_array[80:100, 110:130] = 255
        truth = Image.fromarray(truth_array)

        metrics = evaluate_mask(probabilities, truth)
        visuals = create_visualizations(self.image, probabilities)

        self.assertEqual(metrics["dice"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["true_positive"], 400)
        self.assertTrue(all(name in visuals for name in ("mask", "overlay", "probability")))
        with Image.open(io.BytesIO(visuals["mask"])) as mask:
            self.assertEqual(mask.size, INPUT_SIZE)
            self.assertEqual(mask.getpixel((120, 90)), (34, 211, 238))
            self.assertEqual(mask.getpixel((20, 20)), (0, 0, 0))

    def test_upload_route_returns_artifact_downloads_and_optional_metrics(self):
        truth = Image.new("L", (256, 256), 0)
        truth_pixels = np.asarray(truth).copy()
        truth_pixels[80:100, 110:130] = 255
        truth = Image.fromarray(truth_pixels)

        response = self.client.post(
            "/segment",
            data={
                "image": (png_upload(self.image), "scan.png"),
                "ground_truth": (png_upload(truth), "mask.png"),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"GROUND-TRUTH EVALUATION", response.data)
        self.assertIn(b"Dice coefficient", response.data)

        result_url = re.search(
            r'href="(/results/[^"]+/summary)"', response.data.decode()
        ).group(1)
        summary = self.client.get(result_url)
        self.assertEqual(summary.status_code, 200)
        self.assertTrue(summary.content_type.startswith("application/json"))
        self.assertIn("no-store", summary.headers["Cache-Control"])
        self.assertIn(b'"evaluation"', summary.data)

    def test_missing_checkpoint_is_reported_without_startup_failure(self):
        app = create_app(weights_path=Path(__file__).parent / "not-installed.pt")
        response = app.test_client().get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Model weights are not installed", response.data)

    def test_invalid_upload_is_rejected(self):
        response = self.client.post(
            "/segment",
            data={"image": (io.BytesIO(b"not an image"), "scan.png")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"not a supported JPEG, PNG, or TIFF image", response.data)

    def test_ground_truth_dimensions_must_match(self):
        response = self.client.post(
            "/segment",
            data={
                "image": (png_upload(self.image), "scan.png"),
                "ground_truth": (png_upload(Image.new("L", (128, 128))), "mask.png"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertIn(b"same dimensions as the MRI", response.data)


if __name__ == "__main__":
    unittest.main()

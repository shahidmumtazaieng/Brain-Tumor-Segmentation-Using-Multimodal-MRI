from io import BytesIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


INPUT_SIZE = (256, 256)
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "TIFF"}
THRESHOLD = 0.5


def conv_layer(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.down_1 = conv_layer(3, 64)
        self.down_2 = conv_layer(64, 128)
        self.down_3 = conv_layer(128, 256)
        self.down_4 = conv_layer(256, 512)
        self.down_5 = conv_layer(512, 1024)

        self.up_1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_conv_1 = conv_layer(1024, 512)
        self.up_2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_conv_2 = conv_layer(512, 256)
        self.up_3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv_3 = conv_layer(256, 128)
        self.up_4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv_4 = conv_layer(128, 64)

        self.output = nn.Conv2d(64, 1, kernel_size=1, padding=0)
        self.output_activation = nn.Sigmoid()

    def forward(self, img):
        x1 = self.down_1(img)
        x2 = self.max_pool(x1)
        x3 = self.down_2(x2)
        x4 = self.max_pool(x3)
        x5 = self.down_3(x4)
        x6 = self.max_pool(x5)
        x7 = self.down_4(x6)
        x8 = self.max_pool(x7)
        x9 = self.down_5(x8)

        x = self.up_1(x9)
        x = self.up_conv_1(torch.cat([x, x7], 1))
        x = self.up_2(x)
        x = self.up_conv_2(torch.cat([x, x5], 1))
        x = self.up_3(x)
        x = self.up_conv_3(torch.cat([x, x3], 1))
        x = self.up_4(x)
        x = self.up_conv_4(torch.cat([x, x1], 1))

        return self.output_activation(self.output(x))


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def load_model(weights_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    state_dict = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def open_supported_image(file_stream):
    file_stream.seek(0)
    with Image.open(file_stream) as image:
        image_format = image.format
        if image_format not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError("Use a JPEG, PNG, or TIFF image.")
        if image.width < 1 or image.height < 1 or image.width * image.height > 64_000_000:
            raise ValueError("The image dimensions are not supported.")
        image.load()
        return image.convert("RGB")


def _image_tensor(image):
    resized = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0)


def predict(model, image, device):
    input_tensor = _image_tensor(image).to(device)
    with torch.inference_mode():
        probabilities = model(input_tensor)
    if probabilities.ndim != 4 or probabilities.shape[0] != 1 or probabilities.shape[1] != 1:
        raise RuntimeError("The model returned an unexpected output shape.")
    if probabilities.shape[-2:] != INPUT_SIZE:
        probabilities = F.interpolate(
            probabilities, size=INPUT_SIZE, mode="bilinear", align_corners=False
        )
    probabilities = probabilities[0, 0].detach().cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise RuntimeError("The model returned non-finite probability values.")
    return np.clip(probabilities, 0.0, 1.0)


def _png_bytes(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def image_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def create_visualizations(image, probabilities):
    base = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    rgb = np.asarray(base, dtype=np.uint8)
    mask = probabilities >= THRESHOLD

    mask_rgb = np.zeros_like(rgb)
    mask_rgb[mask] = (34, 211, 238)

    overlay = rgb.copy()
    overlay[mask] = (
        rgb[mask].astype(np.float32) * 0.52
        + np.array([34, 211, 238], dtype=np.float32) * 0.48
    ).astype(np.uint8)

    values = probabilities
    heatmap = np.stack(
        (
            np.clip(1.5 * values, 0, 1),
            np.clip(1.5 - np.abs(2 * values - 1) * 1.5, 0, 1),
            np.clip(1 - 1.5 * values, 0, 1),
        ),
        axis=-1,
    )
    heatmap = (heatmap * 255).astype(np.uint8)

    return {
        "mask": _png_bytes(mask_rgb),
        "overlay": _png_bytes(overlay),
        "probability": _png_bytes(heatmap),
    }


def evaluate_mask(probabilities, ground_truth_image):
    target = ground_truth_image.convert("L").resize(
        INPUT_SIZE, Image.Resampling.NEAREST
    )
    target_mask = np.asarray(target, dtype=np.uint8) >= 128
    predicted_mask = probabilities >= THRESHOLD

    true_positive = int(np.logical_and(predicted_mask, target_mask).sum())
    false_positive = int(np.logical_and(predicted_mask, ~target_mask).sum())
    false_negative = int(np.logical_and(~predicted_mask, target_mask).sum())
    true_negative = int(np.logical_and(~predicted_mask, ~target_mask).sum())

    dice_denominator = 2 * true_positive + false_positive + false_negative
    iou_denominator = true_positive + false_positive + false_negative
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    return {
        "dice": 1.0 if dice_denominator == 0 else 2 * true_positive / dice_denominator,
        "iou": 1.0 if iou_denominator == 0 else true_positive / iou_denominator,
        "precision": (
            0.0 if precision_denominator == 0 else true_positive / precision_denominator
        ),
        "recall": 0.0 if recall_denominator == 0 else true_positive / recall_denominator,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }

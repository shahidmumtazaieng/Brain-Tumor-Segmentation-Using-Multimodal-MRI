import json
import os
import secrets
import threading
import time
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import torch
from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from PIL import Image, UnidentifiedImageError

if __package__:
    from .model import (
        INPUT_SIZE,
        THRESHOLD,
        count_parameters,
        create_visualizations,
        evaluate_mask,
        image_png_bytes,
        load_model,
        open_supported_image,
        predict,
    )
else:
    from model import (
        INPUT_SIZE,
        THRESHOLD,
        count_parameters,
        create_visualizations,
        evaluate_mask,
        image_png_bytes,
        load_model,
        open_supported_image,
        predict,
    )


BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = Path(
    os.environ.get("NEUROVISION_WEIGHTS", str(BASE_DIR / "unet54.pt"))
)
DEVICE = torch.device("cpu")
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_CACHED_RESULTS = 8
RESULT_TTL_SECONDS = 30 * 60


def create_app(weights_path=CHECKPOINT_PATH, model_override=None):
    app = Flask(__name__)
    app.secret_key = os.environ.get("NEUROVISION_SECRET_KEY", secrets.token_hex(32))
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.config["RESULTS"] = OrderedDict()
    app.config["RESULTS_LOCK"] = threading.Lock()

    model = model_override
    model_error = None
    if model is None:
        if not Path(weights_path).is_file():
            model_error = (
                "Model weights are not installed. Place the original unet54.pt "
                "checkpoint in the front folder or set NEUROVISION_WEIGHTS."
            )
        else:
            try:
                model, _ = load_model(weights_path, DEVICE)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
                app.logger.exception("Unable to load model weights from %s", weights_path)
                model_error = "The model checkpoint could not be loaded. Check the server log."

    app.config["SEGMENTATION_MODEL"] = model
    app.config["MODEL_ERROR"] = model_error
    app.config["PARAMETER_COUNT"] = (
        count_parameters(model) if model is not None else None
    )

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            model_error=app.config["MODEL_ERROR"],
            parameter_count=app.config["PARAMETER_COUNT"],
            result=None,
        )

    @app.post("/segment")
    def segment():
        mri_upload = request.files.get("image")
        if mri_upload is None or not mri_upload.filename:
            flash("Choose an MRI image to continue.", "error")
            return redirect(url_for("index"))

        model = app.config["SEGMENTATION_MODEL"]
        if model is None:
            flash(app.config["MODEL_ERROR"], "error")
            return redirect(url_for("index"))

        try:
            image = open_supported_image(mri_upload.stream)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            flash("This file is not a supported JPEG, PNG, or TIFF image.", "error")
            return redirect(url_for("index"))

        ground_truth_upload = request.files.get("ground_truth")
        ground_truth = None
        if ground_truth_upload is not None and ground_truth_upload.filename:
            try:
                ground_truth = open_supported_image(ground_truth_upload.stream)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                flash("The ground-truth mask must be a readable JPEG, PNG, or TIFF image.", "error")
                return redirect(url_for("index"))
            if ground_truth.size != image.size:
                flash("The ground-truth mask must have the same dimensions as the MRI.", "error")
                return redirect(url_for("index"))

        try:
            probabilities = predict(model, image, DEVICE)
            visualizations = create_visualizations(image, probabilities)
        except (RuntimeError, MemoryError) as error:
            app.logger.exception("Prediction failed")
            if "out of memory" in str(error).lower():
                message = "Prediction ran out of memory. Try a smaller source image."
            else:
                message = "Prediction failed. Check the server log and model checkpoint."
            flash(message, "error")
            return redirect(url_for("index"))

        evaluation = (
            evaluate_mask(probabilities, ground_truth) if ground_truth is not None else None
        )
        result_id = secrets.token_urlsafe(18)
        summary = {
            "application": "NeuroVision AI",
            "model": "Original five-level PyTorch U-Net",
            "input_dimensions": list(image.size),
            "model_input_shape": [1, 3, INPUT_SIZE[1], INPUT_SIZE[0]],
            "model_output_shape": [1, 1, INPUT_SIZE[1], INPUT_SIZE[0]],
            "threshold": THRESHOLD,
            "mean_model_probability": float(probabilities.mean()),
            "evaluation": evaluation,
            "disclaimer": "Research demonstration only; not a clinically validated diagnostic device.",
        }

        artifacts = {
            "original": image_png_bytes(image),
            **visualizations,
            "summary": json.dumps(summary, indent=2).encode("utf-8"),
        }
        with app.config["RESULTS_LOCK"]:
            results = app.config["RESULTS"]
            now = time.monotonic()
            expired = [
                cached_id
                for cached_id, (created_at, _) in results.items()
                if now - created_at > RESULT_TTL_SECONDS
            ]
            for cached_id in expired:
                del results[cached_id]
            results[result_id] = (now, artifacts)
            while len(results) > MAX_CACHED_RESULTS:
                results.popitem(last=False)

        result = {
            "original": url_for("result_file", result_id=result_id, asset="original"),
            "mask": url_for("result_file", result_id=result_id, asset="mask"),
            "overlay": url_for("result_file", result_id=result_id, asset="overlay"),
            "probability": url_for("result_file", result_id=result_id, asset="probability"),
            "summary": url_for("result_file", result_id=result_id, asset="summary"),
            "evaluation": evaluation,
            "input_dimensions": image.size,
            "mean_model_probability": summary["mean_model_probability"],
        }
        return render_template(
            "index.html",
            model_error=app.config["MODEL_ERROR"],
            parameter_count=app.config["PARAMETER_COUNT"],
            result=result,
        )

    @app.get("/results/<result_id>/<asset>")
    def result_file(result_id, asset):
        if asset not in {"original", "mask", "overlay", "probability", "summary"}:
            abort(404)
        with app.config["RESULTS_LOCK"]:
            cached_result = app.config["RESULTS"].get(result_id)
            if cached_result and time.monotonic() - cached_result[0] > RESULT_TTL_SECONDS:
                del app.config["RESULTS"][result_id]
                cached_result = None
            artifacts = cached_result[1] if cached_result else None
            content = artifacts.get(asset) if artifacts else None
        if content is None:
            abort(404)
        mime_type = "application/json" if asset == "summary" else "image/png"
        download_name = (
            "neurovision-summary.json" if asset == "summary" else f"neurovision-{asset}.png"
        )
        response = send_file(
            BytesIO(content),
            mimetype=mime_type,
            as_attachment=asset == "summary" or request.args.get("download") == "1",
            download_name=download_name,
        )
        response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    @app.errorhandler(413)
    def upload_too_large(_error):
        flash("The upload exceeds the 16 MB limit.", "error")
        return redirect(url_for("index")), 413

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=12000, debug=False)

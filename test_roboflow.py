
import os
import time
from pathlib import Path

from PIL import Image, ImageDraw
from inference_sdk import InferenceHTTPClient

# -----------------------------
# 1. Configuration
# -----------------------------

image_path = (
    Path(__file__).parent
    / "test"
    / "images"
    / "685b860d412b91f5d4f7f9e643b84452_jpg.rf.2d78193e4021ae5ffb49ecd1060bebd7.jpg"
)

model_id = "chess-pieces-new/19"

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise ValueError(
        "Roboflow API key not found. "
        "Set ROBOFLOW_API_KEY in your terminal."
    )

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# -----------------------------
# 2. Connect to Roboflow
# -----------------------------

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=api_key
)

# -----------------------------
# 3. Run detection
# -----------------------------

print("Running Roboflow detection...")

start_time = time.perf_counter()

result = client.infer(
    str(image_path),
    model_id = "chess-pieces-new/19"
)

inference_time = time.perf_counter() - start_time

print(f"Inference time: {inference_time:.3f} seconds")

# -----------------------------
# 4. Display predictions
# -----------------------------

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)

predictions = result["predictions"]

print(f"\nNumber of detections: {len(predictions)}")

for prediction in predictions:

    x = prediction["x"]
    y = prediction["y"]
    width = prediction["width"]
    height = prediction["height"]

    confidence = prediction["confidence"]
    class_name = prediction["class"]

    # Convert center coordinates to box corners
    x1 = x - width / 2
    y1 = y - height / 2
    x2 = x + width / 2
    y2 = y + height / 2

    # Draw bounding box
    draw.rectangle(
        [x1, y1, x2, y2],
        outline="red",
        width=3
    )

    # Draw label
    label = f"{class_name}: {confidence:.2f}"

    draw.text(
        (x1, max(0, y1 - 15)),
        label,
        fill="red"
    )

    print(
        f"{class_name:15s} "
        f"Confidence: {confidence:.3f} "
        f"Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
    )

# -----------------------------
# 5. Save result
# -----------------------------

output_path = Path(__file__).parent / "roboflow_detection_results.jpg"

image.save(output_path)

print(f"\nResult saved to: {output_path}")

image.show()

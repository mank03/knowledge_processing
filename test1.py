
import torch
import time
from pathlib import Path

from transformers import Owlv2Processor, Owlv2ForObjectDetection

from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ==========================================
# 1. CONFIGURATION
# ==========================================

model_name = "google/owlv2-base-patch16-ensemble"

# Image to process (must be in the same folder as this script)
image_path = Path(__file__).parent / "test" / "images" / "685b860d412b91f5d4f7f9e643b84452_jpg.rf.2d78193e4021ae5ffb49ecd1060bebd7.jpg"
# Detection confidence threshold
threshold = 0.1

# Output image
output_path = "test/output/ss1_detection_results.png"


# ==========================================
# 2. LOAD MODEL
# ==========================================

print("Loading OWLv2 model...")

processor = Owlv2Processor.from_pretrained(model_name)

model = Owlv2ForObjectDetection.from_pretrained(model_name)

# Select device
device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)
model.eval()

print("Model successfully loaded!")
print("Running on:", device)


# ==========================================
# 3. LOAD IMAGE
# ==========================================

# if not image_path.exists():
#     raise FileNotFoundError(f"Image not found: {image_path}")

image = Image.open(image_path).convert("RGB")

print("\nImage loaded successfully!")
print("Image dimensions:", image.size)


# ==========================================
# 4. DEFINE TEXT QUERIES
# ==========================================

queries = [
    "white king chess piece",
    "white queen chess piece",
    "white bishop chess piece",
    "white knight chess piece",
    "white rook chess piece",
    "white pawn chess piece",

    "black king chess piece",
    "black queen chess piece",
    "black bishop chess piece",
    "black knight chess piece",
    "black rook chess piece",
    "black pawn chess piece"
]


# ==========================================
# 5. PREPARE INPUT
# ==========================================

inputs = processor(
    text=[queries],
    images=image,
    return_tensors="pt"
).to(device)


# ==========================================
# 6. RUN OBJECT DETECTION
# ==========================================

print("\nRunning object detection...")

start_time = time.perf_counter()

with torch.inference_mode():
    outputs = model(**inputs)

# Convert predictions to original image coordinates
target_sizes = torch.tensor(
    [image.size[::-1]],
    device=device
)

results = processor.post_process_grounded_object_detection(
    outputs=outputs,
    target_sizes=target_sizes,
    threshold=threshold
)[0]

# Synchronize GPU before measuring elapsed time
if device == "cuda":
    torch.cuda.synchronize()

inference_time = time.perf_counter() - start_time

print("Detection completed!")


# ==========================================
# 7. EXTRACT RESULTS
# ==========================================

boxes = results["boxes"]
scores = results["scores"]
labels = results["labels"]

detection_count = len(boxes)

print("\n========== DETECTION RESULTS ==========")

print("Number of detections:", detection_count)
print(f"Inference time: {inference_time:.3f} seconds")
print(f"Confidence threshold: {threshold}")

for box, score, label in zip(boxes, scores, labels):

    label_id = int(label.item())

    print(
        f"Detected: {queries[label_id]} | "
        f"Confidence: {score.item():.3f} | "
        f"Bounding box: {box.tolist()}"
    )


# ==========================================
# 8. VISUALIZE DETECTIONS
# ==========================================

fig, ax = plt.subplots(figsize=(14, 10))

ax.imshow(image)

for box, score, label in zip(boxes, scores, labels):

    x1, y1, x2, y2 = box.cpu().tolist()

    label_id = int(label.item())

    class_name = queries[label_id]
    confidence = score.item()

    # Draw bounding box
    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor="red",
        facecolor="none"
    )

    ax.add_patch(rect)

    # Draw class label and confidence
    ax.text(
        x1,
        max(0, y1 - 5),
        f"{class_name}: {confidence:.2f}",
        color="white",
        fontsize=9,
        bbox=dict(
            facecolor="red",
            alpha=0.8
        )
    )


# Add title
ax.set_title(
    f"OWLv2 Chess Piece Detection | "
    f"{detection_count} detections"
)

ax.axis("off")

# Save visualization
plt.savefig(
    output_path,
    bbox_inches="tight",
    dpi=200
)

print("\nDetection image saved to:", output_path)

# Display image
plt.show()


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Model:", model_name)
print("Device:", device)
print("Image:", image_path.name)
print("Total detections:", detection_count)
print(f"Inference time: {inference_time:.3f} seconds")

print("\nScript finished successfully!")


from huggingface_hub import hf_hub_download
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

print("Downloading YOLOv8 chess model...")

weights = hf_hub_download(
    repo_id="NAKSTStudio/yolov8m-chess-piece-detection",
    filename="best.pt"
)

model = YOLO(weights)

print("Model successfully loaded!")
print("Classes:", model.names)





image_path = "Chess_pieces/test/images/0b47311f426ff926578c9d738d683e76_jpg.rf.40183eae584a653181bbd795ba3c353f.jpg"

results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.25,
    save=True
)

print("\nDetection results:")

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()

        print(
            f"Class: {model.names[class_id]}, "
            f"Confidence: {confidence:.3f}, "
            f"Bounding box: {coordinates}"
        )

image = Image.open(image_path).convert("RGB")

# Get annotated image from YOLO
annotated_image = results[0].plot()

# Convert BGR to RGB for Matplotlib
annotated_image = annotated_image[:, :, ::-1]

# Display original and annotated images
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

axes[0].imshow(image)
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(annotated_image)
axes[1].set_title("YOLOv8 Chess Piece Detection")
axes[1].axis("off")

plt.tight_layout()
plt.show()

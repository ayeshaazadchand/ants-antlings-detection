
import os
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from ultralytics import YOLO

# ── Load Model ──────────────────────────────────────────
model = YOLO("yolov8n.pt")

# ── Dataset Path ────────────────────────────────────────
train_images = "/root/.cache/kagglehub/datasets/banuprasadb/visdrone-dataset/versions/1/VisDrone_Dataset/VisDrone2019-DET-train/images"

# ── Output Directory ────────────────────────────────────
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# ── Detection & Counting ─────────────────────────────────
images = os.listdir(train_images)[:6]
total_humans = 0
total_cars = 0

for img_name in images:
    img_path = os.path.join(train_images, img_name)
    results = model(img_path, classes=[0, 2])  # 0=person, 2=car

    classes = results[0].boxes.cls.tolist()
    human_count = classes.count(0)
    car_count = classes.count(2)
    total_humans += human_count
    total_cars += car_count

    annotated = results[0].plot()
    save_path = os.path.join(output_dir, f"detected_{img_name}")
    cv2.imwrite(save_path, annotated)
    print(f"{img_name} → Humans: {human_count} | Cars: {car_count}")

print(f"\nTotal Humans: {total_humans} | Total Cars: {total_cars}")

# ── Final Visualization ──────────────────────────────────
saved_images = os.listdir(output_dir)[:4]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("ANTS Antlings - Human & Car Detection System\nVisDrone Dataset Results",
             fontsize=14, fontweight="bold")

for ax, img_name in zip(axes.flatten(), saved_images):
    img_path = os.path.join(output_dir, img_name)
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    ax.set_title(img_name.replace("detected_", ""), fontsize=7)
    ax.axis("off")

person_patch = mpatches.Patch(color="blue", label="Person")
car_patch = mpatches.Patch(color="white", label="Car")
fig.legend(handles=[person_patch, car_patch], loc="lower center", ncol=2, fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "final_visualization.png"), dpi=150, bbox_inches="tight")
plt.show()

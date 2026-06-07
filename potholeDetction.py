# Check GPU
!nvidia-smi
# Clone YOLOv5 repo
!git clone https://github.com/ultralytics/yolov5

# Install dependencies
%cd yolov5
!pip install -r requirements.txt
!pip install opencv-python-headless ultralytics

# Go back to /content for the rest of the work
%cd /content
from google.colab import files

print(" Please upload your dataset ZIP file (e.g., PothholeDataset.zip)") 
uploaded = files.upload()
import os
import zipfile
import io

# Get the first uploaded file name
zip_name = next(iter(uploaded))
dataset_root = "/content/PotholeDataset"

# Create target folder
os.makedirs(dataset_root, exist_ok=True)

# Extract ZIP
with zipfile.ZipFile(io.BytesIO(uploaded[zip_name]), 'r') as z:
    z.extractall(dataset_root)

print(" Dataset extracted to:", dataset_root) 
print(" Top-level folders:") 
!ls /content/PotholeDataset
import os

label_dirs = [
    "/content/PotholeDataset/train/labels",
    "/content/PotholeDataset/valid/labels",
    "/content/PotholeDataset/test/labels",
]

removed_empty = 0
skipped_corrupt = 0
fixed_labels = 0

for path in label_dirs:
    if not os.path.isdir(path):
        print(f" Warning: label directory not found: {path}") 
        continue

    for file in os.listdir(path):
        if not file.endswith(".txt"):
            continue

        fpath = os.path.join(path, file)
        with open(fpath, "r") as f:
            content = f.read().strip()

        # Remove empty label files
        if content == "":
            print("Empty label file removed:", fpath) 
            os.remove(fpath)
            removed_empty += 1
            continue

        lines = content.split("\n")
        new_lines = []

        for line in lines:
            parts = line.strip().split()

            # Skip corrupted lines (need at least: class x_center y_center w h)
            if len(parts) < 5:
                print(" Corrupted label line ignored in:", fpath) 
                skipped_corrupt += 1
                continue

            # Force class id = 0 (pothole)
            parts[0] = "0"
            new_lines.append(" ".join(parts))
            fixed_labels += 1

        # Overwrite file only if there are valid lines
        if new_lines:
            with open(fpath, "w") as f:
                f.write("\n".join(new_lines))
        else:
            print(" All lines invalid, removing file:", fpath) 
            os.remove(fpath)
            removed_empty += 1

print("\n Label cleaning complete!") 
print(f"    Fixed / normalized labels : {fixed_labels}") 
print(f"    Removed empty files       : {removed_empty}") 
print(f"    Skipped corrupted lines   : {skipped_corrupt}")
yaml_content = """\
path: /content/PotholeDataset

train: train/images
val: valid/images
test: test/images

names:
  0: pothole

nc: 1
task: detect
"""

yaml_path = "/content/PotholeDataset/data.yaml"
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(" data.yaml created at:", yaml_path) 
print("----- data.yaml -----")
print(yaml_content)
!grep -R " 1 " -n /content/PotholeDataset || echo " No class 1 found" 
!grep -R " 2 " -n /content/PotholeDataset || echo " No class 2 found"
from ultralytics import YOLO

model = YOLO("yolov8s-seg.pt")

results = model.train(
    data="/content/PotholeDataset/data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    name="pothole_seg_model"
)
# If not already installed (we installed earlier, but this is safe)
!pip install ultralytics opencv-python-headless --quiet
# Step 1: Install dependencies (if not already)
!pip install ultralytics opencv-python-headless --quiet

# Step 2: Import libraries
from ultralytics import YOLO
from google.colab import files
import cv2

# Step 3: Upload your video
uploaded = files.upload()
video_path = list(uploaded.keys())[0]  # automatically get the uploaded file name
print(f" Uploaded video: {video_path}") 

# Step 4: Load your trained YOLO model
model = YOLO("/content/runs/segment/pothole_seg_model/weights/best.pt")

# Step 5: Prepare video capture and output
cap = cv2.VideoCapture(video_path)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))

output_path = "pothole_detected.mp4"
out = cv2.VideoWriter(output_path,
                      cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

# Step 6: Process video frame by frame
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame)     # run inference
    annotated_frame = results[0].plot()  # draw masks/boxes

    out.write(annotated_frame)  # save frame

cap.release()
out.release()
print(f" Detection finished! Video saved as {output_path}") 

# Step 7: Download the output video
files.download(output_path) 




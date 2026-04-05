from ultralytics import YOLO
import os

def train_pose_model():
    """
    Fine-tunes a YOLOv8-Pose model on your custom dataset.
    """
    # 1. Setup Paths
    # We need the absolute path to the data.yaml file for YOLO to find it correctly
    base_dir = os.getcwd() # Assumes you are running from 'pose_to_sim' folder
    data_yaml_path = os.path.join(base_dir, "data", "yolo_dataset", "data.yaml")

    # Check if data exists
    if not os.path.exists(data_yaml_path):
        print(f"Error: Could not find dataset at {data_yaml_path}")
        print("Did you unzip the Roboflow export into 'data/yolo_dataset'?")
        return

    print(f"Starting training with config: {data_yaml_path}")

    # 2. Load the Model
    # 'yolov8n-pose.pt' will auto-download if you don't have it.
    # The '-pose' suffix is critical!
    model = YOLO('yolov8n-pose.pt')  

    # 3. Train
    # imgsz=640: Standard resolution
    # epochs=50: Good starting point for small data (15-20 images)
    # batch=8: Safe for RTX 3050 VRAM. Increase to 16 if it runs fine.
    results = model.train(
        data=data_yaml_path,
        epochs=50,
        imgsz=640,
        batch=8,
        project='models',   # Save results in pose_to_sim/models/
        name='yolo_pose_v1', # Name of this specific run
        device=0,           # Use GPU (0) or CPU ('cpu')
        plots=True          # Save training graphs
    )

    print("Training Complete!")
    print(f"Best model saved at: {results.save_dir}/weights/best.pt")

if __name__ == "__main__":
    train_pose_model()
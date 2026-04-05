import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
from ultralytics import YOLO
import os
import numpy as np
from filters import PoseKalmanSmoother 

# --- CONFIG ---
SKELETON_CONNECTIONS = [
    (5, 6),          # Shoulders
    (5, 7), (7, 9),  # Left Arm
    (6, 8), (8, 10), # Right Arm
    (5, 11), (6, 12),# Torso
    (11, 12),        # Hips
    (11, 13), (13, 15), # Left Leg
    (12, 14), (14, 16)  # Right Leg
]

def run_inference_and_smooth(model_path, input_video, output_video, save_data_path):
    
    # 1. Setup
    # Check if using a local file or downloading the base model
    if model_path.endswith('.pt') and not os.path.exists(model_path) and 'yolov8n' not in model_path:
        print(f"Error: Model not found at {model_path}")
        return
        
    print(f"Loading model: {model_path}...")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(input_video)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {input_video}")
        return

    # Initialize Kalman Filter
    smoother = PoseKalmanSmoother(R=10, Q=0.1) 
    
    # Video Writer Setup
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = int(cap.get(cv2.CAP_PROP_FPS))
    
    os.makedirs(os.path.dirname(output_video), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    # Storage for final data (for the robot)
    all_smoothed_data = []

    print("Processing with Smoothing... (Press 'q' to stop)")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 2. YOLO Inference
        results = model(frame, verbose=False)
        
        if results[0].keypoints is not None:
            # Get Raw Points (17, 2)
            # Check if keypoints exist
            if results[0].keypoints.xy.numel() > 0:
                raw_kpts = results[0].keypoints.xy.cpu().numpy()[0]
                
                # 3. Apply Kalman Filter
                smooth_kpts = smoother.update(raw_kpts)
                
                # Store data for robot later
                all_smoothed_data.append(smooth_kpts)

                # 4. Visualization
                for connection in SKELETON_CONNECTIONS:
                    start, end = connection
                    # DRAW SMOOTH (GREEN)
                    cv2.line(frame, 
                            (int(smooth_kpts[start][0]), int(smooth_kpts[start][1])),
                            (int(smooth_kpts[end][0]),   int(smooth_kpts[end][1])),
                            (0, 255, 0), 3)
            else:
                # If no person detected, append zeros to keep data shape consistent
                all_smoothed_data.append(np.zeros((17, 2)))

        out.write(frame)
        cv2.imshow("Green = Smoothed Skeleton", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # 5. Save Data to File
    final_data = np.array(all_smoothed_data)
    np.save(save_data_path, final_data)
    
    print("-" * 30)
    print(f"Video saved to: {output_video}")
    print(f"Motion Data saved to: {save_data_path}")
    print(f"Data Shape: {final_data.shape}")
    print("-" * 30)

if __name__ == "__main__":
    # Use the Generic Model (Better for Veo/Studio videos)
    MODEL_PATH = "yolov8n-pose.pt" 
    
    # Files
    VIDEO_PATH = os.path.join("data", "raw_videos", "my_video.mp4") 
    OUTPUT_PATH = os.path.join("output", "my_video_inference.mp4")
    DATA_PATH   = os.path.join("data", "processed_pose.npy") 

    run_inference_and_smooth(MODEL_PATH, VIDEO_PATH, OUTPUT_PATH, DATA_PATH)
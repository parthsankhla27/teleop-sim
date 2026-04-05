import cv2
import os

def extract_frames(video_path, output_dir, stride=1):
    """
    Extracts frames from a video file and saves them as images.
    
    Args:
        video_path (str): Path to the input video file.
        output_dir (str): Folder where frames will be saved.
        stride (int): Save every Nth frame (to reduce data size).
    """
    # 1. Check if video exists
    if not os.path.exists(video_path):
        print(f"Error: Video not found at: {os.path.abspath(video_path)}")
        return

    # 2. Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # 3. Open the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video.")
        return

    frame_count = 0
    saved_count = 0
    
    print(f"Processing: {os.path.basename(video_path)}...")

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Save frame if it matches the stride
        if frame_count % stride == 0:
            # Format filename: frame_0000.jpg, frame_0001.jpg...
            filename = f"frame_{saved_count:04d}.jpg"
            save_path = os.path.join(output_dir, filename)
            cv2.imwrite(save_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Done! Extracted {saved_count} frames to '{output_dir}'.")

if __name__ == "__main__":
    # --- CONFIGURATION ---
    
    # 1. Name of your video file
    VIDEO_NAME = "test_motion.mp4" 
    
    # 2. Construct paths (works on Windows/Mac/Linux)
    # Assumes you run this from the 'pose_to_sim' root folder
    RAW_VIDEO_PATH = os.path.join("data", "raw_videos", VIDEO_NAME)
    OUTPUT_FRAMES_DIR = os.path.join("data", "frames")

    # 3. Run Extraction
    # stride=3 means "save every 3rd frame" (30fps video -> 10 images per second)
    extract_frames(RAW_VIDEO_PATH, OUTPUT_FRAMES_DIR, stride=3)
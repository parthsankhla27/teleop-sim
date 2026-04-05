import numpy as np
import matplotlib.pyplot as plt
import os

# --- HELPER FUNCTION (Same math as simulation) ---
def calculate_angle(a, b, c):
    """ Calculates angle at joint 'b' formed by points 'a-b-c'. """
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6: return 0.0
    return np.arccos(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))

def generate_plots(data_path, output_dir):
    # 1. Load Data
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        print("Run 'src/pose_inference.py' first to generate data.")
        return

    motion_data = np.load(data_path)
    num_frames = len(motion_data)
    print(f"Analyzing {num_frames} frames of motion data...")

    # 2. Extract Signals
    # We will track the RIGHT ARM for the report
    # Indices: 6=R_Shoulder, 8=R_Elbow, 10=R_Wrist
    
    wrist_x = []
    wrist_y = []
    elbow_angles = []
    velocities = []

    for i, kpts in enumerate(motion_data):
        if np.sum(kpts) == 0: continue # Skip empty frames

        # Position (Invert Y because images have (0,0) at top-left)
        wrist_x.append(kpts[10][0])
        wrist_y.append(-kpts[10][1]) 

        # Angle (Degrees)
        angle_rad = calculate_angle(kpts[6], kpts[8], kpts[10])
        elbow_angles.append(np.degrees(angle_rad))

        # Velocity (Pixels per frame)
        if i > 0:
            prev_wrist = motion_data[i-1][10]
            curr_wrist = kpts[10]
            # Euclidean distance between frames
            speed = np.linalg.norm(curr_wrist - prev_wrist)
            velocities.append(speed)
        else:
            velocities.append(0)

    # 3. Generate Plots
    os.makedirs(output_dir, exist_ok=True)
    
    # Use a clean style
    plt.style.use('ggplot') 
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 12))
    fig.suptitle(f"Capstone Analysis: Human Motion Tracking", fontsize=16)

    # --- Plot 1: Spatial Trajectory (2D) ---
    axs[0].plot(wrist_x, wrist_y, '-o', markersize=2, color='purple', alpha=0.6)
    axs[0].set_title("Right Wrist Trajectory (2D Plane)")
    axs[0].set_xlabel("Pixel X")
    axs[0].set_ylabel("Pixel Y (Inverted)")
    axs[0].axis('equal') # Keep aspect ratio square so the shape isn't distorted

    # --- Plot 2: Joint Angle Signal ---
    axs[1].plot(elbow_angles, color='blue', linewidth=2, label='Elbow Angle')
    axs[1].set_title("Right Elbow Angle Control Signal")
    axs[1].set_ylabel("Angle (Degrees)")
    axs[1].set_xlabel("Frame Index")
    axs[1].legend()
    axs[1].grid(True)

    # --- Plot 3: Velocity Profile ---
    axs[2].plot(velocities, color='green', linewidth=1, label='Wrist Speed')
    axs[2].set_title("Movement Velocity (Smoothness Check)")
    axs[2].set_ylabel("Speed (Pixels/Frame)")
    axs[2].set_xlabel("Frame Index")
    axs[2].legend()

    # 4. Save
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = os.path.join(output_dir, "final_report_plots.png")
    plt.savefig(save_path, dpi=300)
    
    print("-" * 30)
    print(f"Success! Plots saved to: {save_path}")
    print("-" * 30)
    plt.show()

if __name__ == "__main__":
    # Path configuration
    DATA_PATH = os.path.join("data", "processed_pose.npy")
    OUTPUT_DIR = "experiments"
    
    generate_plots(DATA_PATH, OUTPUT_DIR)
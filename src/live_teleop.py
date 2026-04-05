import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pybullet as p
import pybullet_data
import cv2
from ultralytics import YOLO
import numpy as np
import time
from filters import PoseKalmanSmoother

# --- CONFIGURATION ---
JOINT_MAP = {
    'l_shoulder_roll': 20,  'l_elbow': 22, 'l_hip_pitch': 1, 'l_knee': 4,
    'r_shoulder_roll': 25,  'r_elbow': 27, 'r_hip_pitch': 7, 'r_knee': 10
}

GAIN = 1.1      # Arm/Leg range of motion
BASE_Z = 0.78   # Unitree standing height
SQUAT_SENSITIVITY = 0.01 # INCREASED: How much pixel drop = meters drop

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6: return 0.0
    return np.arccos(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))

def run_live_teleop():
   # 1. SETUP PYBULLET (PROFESSIONAL MODE)
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    
    # --- VISUAL UPGRADES ---
    # Hide Sidebars
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0) 
    # High-Res Shadows
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1) 
    # Dark Grey Background
    p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
    p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
    
    # Darker Floor
    plane_id = p.loadURDF("plane.urdf")
    p.changeVisualShape(plane_id, -1, rgbaColor=[0.6, 0.6, 0.6, 1])
    
    robot_path = os.path.join("data", "unitree_g1", "g1_23dof_mode_10.urdf")
    robot_id = p.loadURDF(robot_path, [0, 0, BASE_Z], useFixedBase=True) 
    
    p.resetDebugVisualizerCamera(2.0, 10, -10, [0, 0, 0.8])

    print("Loading YOLO...")
    model = YOLO("yolov8n-pose.pt") 
    smoother = PoseKalmanSmoother(R=5, Q=0.1) 
    
    cap = cv2.VideoCapture(0) 
    
    ref_hip_y = 0
    calibrated = False
    
    print("-" * 40)
    print("LIVE MODE STARTED")
    print("1. Stand back so feet are visible.")
    print("2. Press 'R' to Calibrate Height (CRITICAL).")
    print("-" * 40)

    while p.isConnected() and cap.isOpened():
        success, frame = cap.read()
        if not success: break

        results = model(frame, verbose=False, conf=0.5)
        vis_frame = frame.copy()

        if results[0].keypoints is not None and results[0].keypoints.xy.numel() > 0:
            raw_kpts = results[0].keypoints.xy.cpu().numpy()[0]
            keypoints = smoother.update(raw_kpts)

            # Draw Skeleton
            for x, y in keypoints:
                if x > 0 and y > 0:
                    cv2.circle(vis_frame, (int(x), int(y)), 4, (0, 255, 0), -1)

            # --- CALIBRATION ---
            keys = p.getKeyboardEvents()
            if ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED:
                ref_hip_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
                calibrated = True
                print(f"CALIBRATED! Ref Hip Y: {ref_hip_y:.1f}")

            # --- ROBOT CONTROL ---
            
            # 1. SQUAT
            if calibrated:
                curr_hip_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
                pixel_diff = curr_hip_y - ref_hip_y
                
                # Positive pixel_diff means you went DOWN in the image
                z_offset = -(pixel_diff * SQUAT_SENSITIVITY) 
                
                # Update Robot Z
                new_z = BASE_Z + z_offset
                p.resetBasePositionAndOrientation(robot_id, [0, 0, new_z], [0,0,0,1])

            # 2. ANGLES
            r_elbow_ang = calculate_angle(keypoints[6], keypoints[8], keypoints[10])
            l_elbow_ang = calculate_angle(keypoints[5], keypoints[7], keypoints[9])
            r_knee_ang = calculate_angle(keypoints[12], keypoints[14], keypoints[16])
            l_knee_ang = calculate_angle(keypoints[11], keypoints[13], keypoints[15])
            r_shoulder_ang = calculate_angle(keypoints[12], keypoints[6], keypoints[8])
            l_shoulder_ang = calculate_angle(keypoints[11], keypoints[5], keypoints[7])
            r_hip_ang = calculate_angle(keypoints[6], keypoints[12], keypoints[14])
            l_hip_ang = calculate_angle(keypoints[5], keypoints[11], keypoints[13])

            # 3. JOINTS
            
            #ELBOWS #######################################3
            p.resetJointState(robot_id, JOINT_MAP['r_elbow'], (r_elbow_ang * GAIN) - 1.57)
            p.resetJointState(robot_id, JOINT_MAP['l_elbow'], (l_elbow_ang * GAIN) - 1.57)
            
            #SHOULDERS ########################################
            p.resetJointState(robot_id, JOINT_MAP['r_shoulder_roll'], -(r_shoulder_ang * GAIN))
            p.resetJointState(robot_id, JOINT_MAP['l_shoulder_roll'],  (l_shoulder_ang * GAIN))

            # KNEES ############################################
            #Added max(0, ...) so it never hyperextends forward
            
            val_r_knee = max(0, (np.pi - (r_knee_ang * GAIN)) * 1.2)
            val_l_knee = max(0, (np.pi - (l_knee_ang * GAIN)) * 1.2)

            p.resetJointState(robot_id, JOINT_MAP['r_knee'], val_r_knee)
            p.resetJointState(robot_id, JOINT_MAP['l_knee'], val_l_knee)
            
            # HIPS #####################################
            p.resetJointState(robot_id, JOINT_MAP['r_hip_pitch'], -(np.pi - r_hip_ang) * 1.5)
            p.resetJointState(robot_id, JOINT_MAP['l_hip_pitch'], -(np.pi - l_hip_ang) * 1.5) 

        cv2.imshow("Live Teleop", vis_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()
    p.disconnect()

if __name__ == "__main__":
    run_live_teleop()
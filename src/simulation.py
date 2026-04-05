import pybullet as p
import pybullet_data
import numpy as np
import time
import os

# --- CONFIGURATION ---
JOINT_MAP = {
    'l_shoulder_roll': 20,  'l_elbow': 22, 'l_hip_pitch': 1, 'l_knee': 4,
    'r_shoulder_roll': 25,  'r_elbow': 27, 'r_hip_pitch': 7, 'r_knee': 10
}

GAIN = 1      
BASE_Z = 0.9  

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6: return 0.0
    return np.arccos(np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0))

def run_simulation(data_path):
    motion_data = np.load(data_path)
    print(f"Loaded {len(motion_data)} frames.")

    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1) 
    
    p.loadURDF("plane.urdf")
    
    # Load Unitree G1
    robot_path = os.path.join("data", "unitree_g1", "g1_23dof_mode_10.urdf")
    robot_id = p.loadURDF(robot_path, [0, 0, BASE_Z], useFixedBase=True) 
    
    p.resetDebugVisualizerCamera(2.0, 10, -10, [0, 0, 0.8])

    if len(motion_data) > 0:
        first_frame = motion_data[0]
        ref_hip_y = (first_frame[11][1] + first_frame[12][1]) / 2.0
    else:
        return

    print("Starting Infinite Loop... (Close window to stop)")

    # --- INFINITE LOOP ---
    while p.isConnected():
        for keypoints in motion_data:
            # Check if window was closed during the loop
            if not p.isConnected(): 
                break

            if np.sum(keypoints) == 0: continue

            # 1. SQUAT ANIMATION
            curr_hip_y = (keypoints[11][1] + keypoints[12][1]) / 2.0
            pixel_diff = curr_hip_y - ref_hip_y
            z_offset = -(pixel_diff * 0.0025)
            p.resetBasePositionAndOrientation(robot_id, [0, 0, BASE_Z + z_offset], [0,0,0,1])

            # 2. CALCULATE ANGLES
            r_elbow_ang = calculate_angle(keypoints[6], keypoints[8], keypoints[10])
            l_elbow_ang = calculate_angle(keypoints[5], keypoints[7], keypoints[9])
            r_knee_ang = calculate_angle(keypoints[12], keypoints[14], keypoints[16])
            l_knee_ang = calculate_angle(keypoints[11], keypoints[13], keypoints[15])
            r_shoulder_ang = calculate_angle(keypoints[12], keypoints[6], keypoints[8])
            l_shoulder_ang = calculate_angle(keypoints[11], keypoints[5], keypoints[7])
            r_hip_ang = calculate_angle(keypoints[6], keypoints[12], keypoints[14])
            l_hip_ang = calculate_angle(keypoints[5], keypoints[11], keypoints[13])

            # 3. APPLY JOINTS
            
            #ELBOWS
            # Math: 3.14 (Straight). Robot: Needs ~1.57 to be straight.
            # Math: 1.57 (Bent).     Robot: Needs ~0.0 to be bent.
            # Action: Angle - 1.57

            val_r = (r_elbow_ang * GAIN) - 1.57
            val_l = (l_elbow_ang * GAIN) - 1.57

            p.resetJointState(robot_id, JOINT_MAP['r_elbow'], val_r)
            p.resetJointState(robot_id, JOINT_MAP['l_elbow'], val_l)
            
            #SHOULDERS
            p.resetJointState(robot_id, JOINT_MAP['r_shoulder_roll'], -(r_shoulder_ang * GAIN))
            p.resetJointState(robot_id, JOINT_MAP['l_shoulder_roll'], (l_shoulder_ang * GAIN))
            
            # HIPS (Pitch Axis)
            # Fix: Removed the negative sign so legs swing FORWARD
            p.resetJointState(robot_id, JOINT_MAP['r_hip_pitch'], (np.pi - r_hip_ang))
            p.resetJointState(robot_id, JOINT_MAP['l_hip_pitch'], (np.pi - l_hip_ang))

            # KNEES
            # Fix: Unitree knees bend with a positive value
            p.resetJointState(robot_id, JOINT_MAP['r_knee'], (np.pi - r_knee_ang))
            p.resetJointState(robot_id, JOINT_MAP['l_knee'], (np.pi - l_knee_ang))

            time.sleep(1./30.)
        
        # Optional: Add a tiny pause before restarting the loop
        # time.sleep(0.5) 

if __name__ == "__main__":
    run_simulation(os.path.join("data", "processed_pose.npy"))
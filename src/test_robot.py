import pybullet as p
import pybullet_data
import time
import math

def test_motors():
    # 1. Setup
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.8)
    p.loadURDF("plane.urdf")
    
    # Fix orientation and lift position (Z=1.5 to clear floor)
    start_ori = p.getQuaternionFromEuler([1.57, 0, 0])
    robot_id = p.loadURDF("humanoid/humanoid.urdf", [0, 0, 3.5], start_ori, useFixedBase=True)

    # Indices from your debug table
    R_SHOULDER, R_ELBOW = 3, 4
    L_SHOULDER, L_ELBOW = 6, 7
    R_HIP, R_KNEE = 9, 10
    L_HIP, L_KNEE = 12, 13

    print("Starting Motor Test... Watch the robot wave!")
    
    t = 0
    while True:
        t += 0.05
        
        # --- 1. REVOLUTE JOINTS (Elbows/Knees) ---
        # Takes 1 float value
        elbow_angle = 1.5 + 1.0 * math.sin(t) # Oscillate between 0.5 and 2.5
        knee_angle  = 1.0 + 0.5 * math.sin(t)
        
        p.resetJointState(robot_id, R_ELBOW, elbow_angle)
        p.resetJointState(robot_id, L_ELBOW, elbow_angle)
        p.resetJointState(robot_id, R_KNEE, knee_angle)
        p.resetJointState(robot_id, L_KNEE, knee_angle)

        # --- 2. SPHERICAL JOINTS (Shoulders/Hips) ---
        # Takes 4 floats (Quaternion [x,y,z,w])
        # We create a rotation around the X-axis (Arms lifting side to side)
        shoulder_angle = 1.0 * math.sin(t)
        
        # Convert Euler Angle (Roll, Pitch, Yaw) to Quaternion
        # Try rotating around X (0) or Y (1) to see which way the arm lifts
        quat_r = p.getQuaternionFromEuler([shoulder_angle, 0, 0]) 
        quat_l = p.getQuaternionFromEuler([-shoulder_angle, 0, 0]) # Negative for left

        # Use 'resetJointStateMultiDof' for Type 2 joints
        p.resetJointStateMultiDof(robot_id, R_SHOULDER, quat_r)
        p.resetJointStateMultiDof(robot_id, L_SHOULDER, quat_l)
        
        # Hips (Bend forward/back)
        hip_angle = 0.5 * math.sin(t)
        quat_hip = p.getQuaternionFromEuler([hip_angle, 0, 0])
        p.resetJointStateMultiDof(robot_id, R_HIP, quat_hip)
        p.resetJointStateMultiDof(robot_id, L_HIP, quat_hip)

        time.sleep(1./30.)

if __name__ == "__main__":
    test_motors()
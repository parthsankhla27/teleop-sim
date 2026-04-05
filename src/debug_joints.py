import pybullet as p
import pybullet_data
import os

def inspect_robot():
    p.connect(p.DIRECT) 
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    
    # --- POINT TO THE NEW ROBOT ---
    # Make sure this filename matches exactly what is in your folder!
    robot_path = os.path.join("data", "unitree_g1", "g1_23dof_mode_10.urdf")
    
    if not os.path.exists(robot_path):
        print(f"Error: File not found at {robot_path}")
        return

    print(f"Loading Unitree G1 from: {robot_path}...")
    
    # Unitree robots usually stand up correctly (Z-up), so we don't need rotation here
    robot_id = p.loadURDF(robot_path, [0,0,1], useFixedBase=True)
    
    num_joints = p.getNumJoints(robot_id)
    print(f"Total Joints found: {num_joints}")
    print("-" * 50)
    print(f"{'ID':<5} | {'Joint Name':<30} | {'Type'}")
    print("-" * 50)
    
    for i in range(num_joints):
        info = p.getJointInfo(robot_id, i)
        joint_name = info[1].decode('utf-8')
        joint_type = info[2] # 0=Revolute, 4=Fixed
        print(f"{i:<5} | {joint_name:<30} | {joint_type}")
        
if __name__ == "__main__":
    inspect_robot()
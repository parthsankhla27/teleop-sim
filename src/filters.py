import numpy as np
from filterpy.kalman import KalmanFilter

class PoseKalmanSmoother:
    """
    Tracks 17 keypoints using 17 separate Kalman Filters.
    """
    def __init__(self, R=5, Q=0.1):
        """
        Args:
            R (float): Measurement noise (Higher = trust model more, smoother but more lag).
            Q (float): Process noise (Higher = trust measurement more, less lag but jittery).
        """
        self.filters = []
        self.num_kpts = 17
        
        # Initialize 17 filters (one for each (x,y) point)
        for i in range(self.num_kpts):
            kf = KalmanFilter(dim_x=4, dim_z=2)
            
            # State vector [x, y, vx, vy] (Position + Velocity)
            kf.x = np.zeros(4) 
            
            # State Transition Matrix (F) - Constant Velocity Model
            kf.F = np.array([[1, 0, 1, 0],
                             [0, 1, 0, 1],
                             [0, 0, 1, 0],
                             [0, 0, 0, 1]])
            
            # Measurement Function (H) - We measure only [x, y]
            kf.H = np.array([[1, 0, 0, 0],
                             [0, 1, 0, 0]])
            
            # Measurement Noise (R)
            kf.R *= R
            
            # Process Noise (Q)
            kf.Q *= Q
            
            # Initial Covariance (P)
            kf.P *= 100
            
            self.filters.append(kf)

    def update(self, raw_kpts):
        """
        Args:
            raw_kpts (np.array): Shape (17, 2) - Raw (x,y) from YOLO
        Returns:
            smoothed_kpts (np.array): Shape (17, 2) - Filtered (x,y)
        """
        smoothed = []
        
        for i, (x, y) in enumerate(raw_kpts):
            kf = self.filters[i]
            
            # If point is missing (0,0), just predict (don't correct)
            if x == 0 and y == 0:
                kf.predict()
                sx, sy = kf.x[0], kf.x[1]
            else:
                kf.predict()
                kf.update([x, y])
                sx, sy = kf.x[0], kf.x[1]
            
            smoothed.append([sx, sy])
            
        return np.array(smoothed)
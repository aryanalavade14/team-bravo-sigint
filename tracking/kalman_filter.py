
import numpy as np

class KalmanFilter2D:
    """
    2D Constant Velocity Kalman Filter.

    State:
    [x, y, vx, vy]
    x, y   = position in metres
    vx, vy = velocity in metres per second
    """

    def __init__(self, initial_position, dt=1.0):
        x, y = initial_position

        # State vector: position and velocity
        self.state = np.array([
            [float(x)],
            [float(y)],
            [0.0],
            [0.0]
        ])

        self.dt = float(dt)

        # State transition matrix
        self.F = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        # Measurement matrix: we measure only x and y
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        # Initial uncertainty
        self.P = np.eye(4) * 100.0

        # Measurement noise
        self.R = np.eye(2) * 5.0

        # Process noise
        self.Q = np.eye(4) * 0.1

    def predict(self, dt=None):
        """Predict the next position and velocity."""

        if dt is not None:
            self.dt = float(dt)

            self.F = np.array([
                [1, 0, self.dt, 0],
                [0, 1, 0, self.dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ], dtype=float)

        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q

        return self.get_state()

    def update(self, measured_position):
        """Correct the prediction using a new measured position."""

        measurement = np.array(
            measured_position, dtype=float
        ).reshape(2, 1)

        innovation = measurement - self.H @ self.state

        S = self.H @ self.P @ self.H.T + self.R

        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ innovation

        identity = np.eye(4)

        self.P = (
            (identity - K @ self.H)
            @ self.P
            @ (identity - K @ self.H).T
            + K @ self.R @ K.T
        )

        return self.get_state()

    def get_state(self):
        """Return estimated position and velocity."""

        return {
            "position_xy_m": [
                float(self.state[0, 0]),
                float(self.state[1, 0])
            ],
            "velocity_xy_mps": [
                float(self.state[2, 0]),
                float(self.state[3, 0])
            ]
        }
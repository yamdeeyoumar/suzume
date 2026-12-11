import gymnasium as gym
from pathlib import Path
import mujoco
import numpy as np
import math
from gymnasium.utils.env_checker import check_env

class ChairEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_scale = 0.1
        model_path = (
            Path(__file__).resolve().parent.parent
            / "model"
            / "chair.xml"
        )
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.action_space = gym.spaces.Box(-1,1,(6,), np.float32)
        low = np.array([-1,-1,-1,-np.inf,-np.inf,-np.inf],dtype=np.float32)
        high = np.array([1,1,1,np.inf,np.inf,np.inf],dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self.frame_skip = 20
        self.episode_duration = 5.0

        self.actuator_names = [
        "bracket1_servo",
        "leg1_servo",
        "bracket2_servo",
        "leg2_servo",
        "bracket3_servo",
        "leg3_servo",
        ]

        self.actuator_ids = []
        for name in self.actuator_names:
            self.actuator_ids.append(self.model.actuator(name).id)
        
    def get_observation(self):
        mujoco.mj_forward(self.model, self.data)
        rotation = self.data.site("imu").xmat.reshape(3, 3)
        gyro = self.data.sensor("seat_gyro").data.copy()
        return np.concatenate((rotation[2, :].copy(), gyro)).astype(np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        return self.get_observation(), {}

    def apply_action(self, action):
        action = np.clip(action, -1, 1)
        for i, actuator_id in enumerate(self.actuator_ids):
                self.data.ctrl[actuator_id] = action[i]

    def get_reward(self, observation):
         return float(observation[2])

    def has_fallen(self):
        terminated = bool(observation[2] < math.cos(math.radians(44)))
        return terminated

    def step(self, action):
        self.apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        observation = self.get_observation()
        reward = self.get_reward(observation)
        truncated = bool(self.data.time >= self.episode_duration)
        terminated = self.has_fallen()
        info = {}
        return observation, reward, terminated, truncated, info

if __name__ == "__main__":
    env = ChairEnv()
    observation, info = env.reset(seed=42)
    action = np.zeros(6, dtype=np.float32)
    observation, reward, terminated, truncated, info = env.step(action)

    check_env(env, skip_render_check=True)

    print("Time:", env.data.time)
    print("Observation:", observation)
    print("Reward:", reward)
    print("Ended:", terminated, truncated)      
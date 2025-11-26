import gymnasium as gym
import numpy as np
from ai2thor.controller import Controller

class ThorEnv(gym.Env):
    """
    Custom Gymnasium environment wrapper for AI2-THOR kitchen simulation.
    The agent navigates to a target object using discrete actions.
    """
    def __init__(self, scene="FloorPlan1", width=800, height=600, max_steps=100):
        super(ThorEnv, self).__init__()
        
        # Initialize AI2-THOR controller
        self.controller = Controller(
            scene=scene,
            width=width,
            height=height,
            renderDepthImage=False,
            renderInstanceSegmentation=False
        )
        
        # Define action space: discrete actions
        self.actions = [
            "MoveAhead", "MoveBack", "MoveLeft", "MoveRight",
            "RotateLeft", "RotateRight"
        ]
        self.action_space = gym.spaces.Discrete(len(self.actions))
        
        # Define observation space: agent position (x, y, z) and rotation (y)
        # Assuming positions are floats, normalize or clip if needed
        self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(4,), dtype=np.float32)
        
        self.max_steps = max_steps
        self.current_step = 0
        self.target_object = None
        self.target_position = None
        self.prev_distance = None
        
    def reset(self, seed=None, options=None):
        """
        Reset the environment to initial state.
        Choose a random target object (e.g., Apple) and reset agent.
        """
        super().reset(seed=seed)
        
        # Reset the scene
        self.controller.reset(scene="FloorPlan1")
        
        # Get initial event
        event = self.controller.step("Pass")
        
        # Choose target object: find an object with 'Apple' in name, or random if none
        objects = event.metadata['objects']
        apple_objects = [obj for obj in objects if 'Apple' in obj['name']]
        if apple_objects:
            self.target_object = apple_objects[0]  # Take the first Apple
        else:
            # Assumption: If no Apple, select the first object as target for demo purposes
            self.target_object = objects[0] if objects else None
        self.target_position = np.array([
            self.target_object['position']['x'],
            self.target_object['position']['y'],
            self.target_object['position']['z']
        ])
        
        # Reset step counter
        self.current_step = 0
        
        # Get initial observation
        obs = self._get_observation(event)
        
        # Set initial distance
        agent_pos = np.array([
            event.metadata['agent']['position']['x'],
            event.metadata['agent']['position']['z']  # Only x and z
        ])
        target_pos = np.array([
            self.target_position[0],  # x
            self.target_position[2]   # z
        ])
        self.prev_distance = np.linalg.norm(agent_pos - target_pos)
        
        info = {
            'target': self.target_object['name'] if self.target_object else 'None',
            'target_pos': self.target_position.tolist() if self.target_object else None
        }
        
        return obs, info
    
    def step(self, action):
        """
        Perform an action and return observation, reward, done, info.
        """
        action_str = self.actions[action]
        
        # Perform action
        event = self.controller.step(action_str)
        
        # Get new observation
        obs = self._get_observation(event)
        
        # Calculate reward
        reward = self._calculate_reward(event)
        
        # Check if done
        self.current_step += 1
        done = self.current_step >= self.max_steps or self._is_done(event)
        
        info = {
            'action': action_str,
            'position': event.metadata['agent']['position'],
            'target': self.target_object['name'] if self.target_object else None
        }
        
        return obs, reward, done, False, info
    
    def _get_observation(self, event):
        """
        Extract observation from event metadata.
        Returns agent position (x, y, z) and rotation (y).
        """
        agent = event.metadata['agent']
        pos = agent['position']
        rot = agent['rotation']
        obs = np.array([pos['x'], pos['y'], pos['z'], rot['y']], dtype=np.float32)
        return obs
    
    def _calculate_reward(self, event):
        """
        Simple reward: -0.01 per step, +positive for getting closer, +2 if close to target.
        """
        agent_pos = np.array([
            event.metadata['agent']['position']['x'],
            event.metadata['agent']['position']['z']
        ])
        target_pos = np.array([
            self.target_position[0],
            self.target_position[2]
        ])
        
        current_distance = np.linalg.norm(agent_pos - target_pos)
        
        reward = -0.01
        
        if self.prev_distance is not None:
            # Reward for reducing distance
            distance_change = self.prev_distance - current_distance
            reward += distance_change * 0.1  # Scale factor
        
        if current_distance < 0.5:  # Close enough
            reward += 2.0
        
        self.prev_distance = current_distance
        
        return reward
    
    def _is_done(self, event):
        """
        Episode ends if agent is close to target (x,z distance < 0.5).
        """
        agent_pos = np.array([
            event.metadata['agent']['position']['x'],
            event.metadata['agent']['position']['z']
        ])
        target_pos = np.array([
            self.target_position[0],
            self.target_position[2]
        ])
        distance = np.linalg.norm(agent_pos - target_pos)
        return distance < 0.5
    
    def close(self):
        """
        Close the environment.
        """
        self.controller.stop()
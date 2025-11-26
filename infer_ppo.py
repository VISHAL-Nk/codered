"""
Inference script for PPO agent in AI2-THOR kitchen environment.
Loads the trained model and runs autonomous navigation.
"""

import os
import numpy as np
import time
from stable_baselines3 import PPO
from kitchen_env import ThorEnv

def main():
    # Create the environment
    env = ThorEnv(max_steps=50)  # Shorter for inference demo
    
    # Load the trained model
    model_path = "./models/ppo_kitchen_agent.zip"
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run train_ppo.py first.")
        return
    
    model = PPO.load(model_path)
    print("Model loaded successfully.")
    
    # Reset the environment
    obs, info = env.reset()
    print("Environment reset. Initial observation:", obs)
    print("Target object:", info.get('target', 'Unknown'))
    print("Target position:", info.get('target_pos', 'Unknown'))
    
    # Run inference for a number of steps
    num_steps = 20  # Shorter for demo visibility
    total_reward = 0
    
    for step in range(num_steps):
        # Predict action
        action, _states = model.predict(obs, deterministic=True)
        
        # Step the environment
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        
        # Compute current distance to target
        agent_pos = np.array([obs[0], obs[2]])  # x, z
        target_pos = np.array([info['target_pos'][0], info['target_pos'][2]]) if info.get('target_pos') else np.array([0, 0])
        distance = np.linalg.norm(agent_pos - target_pos)
        
        # Print details
        print(f"Step {step+1}: Action={info['action']}, Distance={distance:.3f}, Reward={reward:.3f}, Total Reward={total_reward:.3f}")
        
        time.sleep(0.5)  # Pause for visibility
        
        if done:
            print("Agent reached the apple! Stopping inference.")
            break
    
    print(f"Inference completed. Total reward: {total_reward:.3f}")
    
    # Keep the window open for demo
    input("Press ENTER to close the simulation window...")
    
    # Close the environment
    env.close()

if __name__ == "__main__":
    main()
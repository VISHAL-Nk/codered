"""
Training script for PPO agent in AI2-THOR kitchen environment.
Trains a simple RL agent to navigate to a target object.
"""

import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from kitchen_env import ThorEnv

def main():
    # Create the environment
    # Use vectorized env for stability, but single for simplicity
    env = ThorEnv(max_steps=100)
    
    # Create PPO model
    model = PPO(
        "MlpPolicy",  # Multi-layer perceptron policy
        env,
        verbose=1,    # Print training progress
        tensorboard_log="./logs/",  # Log to tensorboard
        learning_rate=3e-4,
        n_steps=2048,  # Number of steps per update
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        device='cpu'  # Force CPU to avoid GPU warnings
    )
    
    # Train the model for a short number of timesteps (fast prototype)
    total_timesteps = 20000  # Adjust as needed, should finish quickly
    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    
    # Save the trained model
    model_dir = "./models/"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "ppo_kitchen_agent")
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Close the environment
    env.close()

if __name__ == "__main__":
    main()
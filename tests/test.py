#!/usr/bin/env python3
"""
Load a trained PPO model and watch it perform in the environment.
"""

import gymnasium as gym
import numpy as np
import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
import time

# Import your environment class
from src.env import ParkingPPOEnv 

# Path to the saved model
# Use the most recent curriculum training with 23D radar observations
# MODEL_PATH = "ppo_curriculum_logs_TEST2/Phase4_90pct/best_model.zip"
MODEL_PATH = "ppo_hrl_logs/Phase4_75pct/best_model.zip"  # <-- UPDATE THIS PATH TO YOUR MODEL


def test_model(debug=False):
    # 1. Create the environment
    # We use render_mode="human" to see the simulation
    env = ParkingPPOEnv(render_mode="human") # <--- CORRECTED CLASS NAME
    env.debug_radar = debug  # Add debug flag
    env.use_hierarchical_control = True  # Disable MPC for Phase1_Basic testing
    env.occupancy_ratio = 0.95 # FORCE 0% obstacles (Phase1_Basic setting)
    
    # Optional: If you want to see episode stats, you can wrap it
    # from gymnasium.wrappers import RecordEpisodeStatistics
    # env = RecordEpisodeStatistics(env)

    # 2. Load the trained model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        return
        
    print(f"Loading model from {MODEL_PATH}...")
    model = PPO.load(MODEL_PATH)
    print("Model loaded.")

    # 3. Create test configurations (2 tests for each section)
    test_configs = [
        # Upper section (2 tests)
        {"section": "Upper", "name": "Upper-1"},
        {"section": "Upper", "name": "Upper-2"},
        # Left section (2 tests)
        {"section": "Left", "name": "Left-1"},
        {"section": "Left", "name": "Left-2"},
        # Middle section (2 tests)
        {"section": "Middle", "name": "Middle-1"},
        {"section": "Middle", "name": "Middle-2"},
         {"section": "Middle", "name": "Middle-3"},
        # Right section (2 tests)
        {"section": "Right", "name": "Right-1"},
        {"section": "Right", "name": "Right-2"},
    ]
    
    num_episodes = len(test_configs)
    max_steps = 500
    results = {}
    
    # 4. Run the test loop with specific sections
    for ep, config in enumerate(test_configs):
        # Force specific section for this test
        env.force_section = config["section"]
        
        obs, info = env.reset()
        terminated = False
        truncated = False
        episode_reward = 0
        step = 0
        print(f"\n--- Test {ep + 1}/{num_episodes}: {config['name']} (Section: {config['section']}) ---")
        
        while not (terminated or truncated) and step < max_steps:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            time.sleep(0.01)
        
        success = info.get('is_success', False)
        print(f"{config['name']} finished after {step} steps.")
        print(f"Episode Reward: {episode_reward:.2f}")
        if success:
            print("Status: ✓ PARKED SUCCESSFULLY!")
        else:
            print("Status: ✗ Failed (crashed or timed out).")
        
        # Track results
        results[config['name']] = {
            'section': config['section'],
            'steps': step,
            'reward': episode_reward,
            'success': success
        }
    
    # 5. Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    successes = sum(1 for r in results.values() if r['success'])
    total = len(results)
    print(f"Total: {successes}/{total} successful ({100*successes/total:.1f}%)")
    for test_name, result in results.items():
        status = "✓" if result['success'] else "✗"
        print(f"  {status} {test_name:15} | {result['section']:8} | Reward: {result['reward']:7.2f} | Steps: {result['steps']:3}")

    # 4. Close the environment
    env.close()
    print("\nTesting complete.")

if __name__ == "__main__":
    import sys
    debug_mode = "--debug" in sys.argv
    test_model(debug=debug_mode)
#!/usr/bin/env python3
"""
Test Trained HRL Model with Interactive Selection

This script:
1. Lists all trained models in ppo_hrl_logs/
2. Lets you pick which model to test
3. Lets you choose occupancy level
4. Tests the trained agent (RL selects waypoints, MPC executes)
5. Shows success rate and detailed results
"""

import gymnasium as gym
import numpy as np
import sys
import os
from collections import Counter
from pathlib import Path
from typing import Dict, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from stable_baselines3 import PPO
from src.env import ParkingPPOEnv
import time


def find_trained_models(log_dir: str = "ppo_hrl_logs") -> Dict[str, str]:
    """Find all trained models in directory."""
    models = {}
    
    if not os.path.exists(log_dir):
        print(f"❌ Directory not found: {log_dir}")
        return models
    
    # Find all Phase directories
    phase_dirs = sorted([d for d in os.listdir(log_dir) 
                        if os.path.isdir(os.path.join(log_dir, d)) and d.startswith("Phase")])
    
    for phase_dir in phase_dirs:
        phase_path = os.path.join(log_dir, phase_dir)
        
        # Check for best_model.zip
        best_model = os.path.join(phase_path, "best_model.zip")
        if os.path.exists(best_model):
            models[f"{phase_dir}/best"] = best_model
        
        # Check for final_model.zip
        final_model = os.path.join(phase_path, "final_model.zip")
        if os.path.exists(final_model):
            models[f"{phase_dir}/final"] = final_model
    
    return models


def select_model() -> Optional[str]:
    """Interactive menu to select a trained model."""
    models = find_trained_models()
    
    if not models:
        print("\n❌ No trained models found in ppo_hrl_logs/")
        return None
    
    print("\n" + "="*80)
    print("AVAILABLE TRAINED MODELS")
    print("="*80)
    
    model_list = sorted(list(models.keys()))
    for i, name in enumerate(model_list, 1):
        print(f"  {i}. {name}")
    
    while True:
        try:
            choice = int(input(f"\nSelect model (1-{len(model_list)}): "))
            if 1 <= choice <= len(model_list):
                selected = model_list[choice - 1]
                model_path = models[selected]
                print(f"✓ Selected: {selected}")
                return model_path
            else:
                print(f"❌ Please enter a number between 1 and {len(model_list)}")
        except (ValueError, KeyError):
            print("❌ Invalid input")


def select_occupancy() -> float:
    """Interactive menu to select occupancy level."""
    print("\n" + "="*80)
    print("OCCUPANCY LEVEL (Obstacle Density)")
    print("="*80)
    print("  1. Phase 1 Basic  (0% - No obstacles)")
    print("  2. Phase 2        (25% - Light)")
    print("  3. Phase 3        (50% - Medium)")
    print("  4. Phase 4        (75% - Heavy)")
    print("  5. Phase 5        (90% - Very Heavy)")
    print("  6. Custom value")
    
    while True:
        try:
            choice = int(input("\nSelect occupancy (1-6): "))
            occupancies = [0.0, 0.25, 0.50, 0.75, 0.90]
            
            if 1 <= choice <= 5:
                occ = occupancies[choice - 1]
                phase_names = ["Basic", "25%", "50%", "75%", "90%"]
                print(f"✓ Selected: Phase {choice} - {phase_names[choice-1]} ({occ:.0%})")
                return occ
            elif choice == 6:
                val = float(input("Enter occupancy (0.0-1.0): "))
                if 0.0 <= val <= 1.0:
                    print(f"✓ Selected: {val:.0%}")
                    return val
                else:
                    print("❌ Enter value between 0.0 and 1.0")
            else:
                print("❌ Enter 1-6")
        except ValueError:
            print("❌ Invalid input")


def select_episodes() -> int:
    """Interactive menu for number of episodes."""
    print("\n" + "="*80)
    print("NUMBER OF TEST EPISODES")
    print("="*80)
    print("  1. Quick     (3 episodes - 1 min)")
    print("  2. Standard  (9 episodes - 3 min)")
    print("  3. Thorough  (20 episodes - 7 min)")
    print("  4. Custom")
    
    while True:
        try:
            choice = int(input("\nSelect (1-4): "))
            if choice == 1:
                print("✓ Quick: 3 episodes")
                return 3
            elif choice == 2:
                print("✓ Standard: 9 episodes")
                return 9
            elif choice == 3:
                print("✓ Thorough: 20 episodes")
                return 20
            elif choice == 4:
                num = int(input("Enter number of episodes: "))
                if num > 0:
                    print(f"✓ Custom: {num} episodes")
                    return num
                else:
                    print("❌ Enter positive number")
            else:
                print("❌ Enter 1-4")
        except ValueError:
            print("❌ Invalid input")


def select_render() -> bool:
    """Interactive menu for rendering."""
    print("\n" + "="*80)
    print("VISUALIZATION")
    print("="*80)
    print("  1. With visualization (slower)")
    print("  2. Headless mode (faster)")
    
    while True:
        try:
            choice = int(input("\nSelect (1-2): "))
            if choice == 1:
                print("✓ Visualization ON")
                return True
            elif choice == 2:
                print("✓ Visualization OFF (headless)")
                return False
            else:
                print("❌ Enter 1 or 2")
        except ValueError:
            print("❌ Invalid input")


def test_trained_model(model_path: str, occupancy: float, num_episodes: int, render: bool):
    """
    Test a trained HRL model.
    
    Args:
        model_path: Path to trained PPO model
        occupancy: Parking lot occupancy (0.0-1.0)
        num_episodes: Number of episodes to test
        render: Whether to visualize
    """
    
    # Create environment in HRL mode
    env = ParkingPPOEnv(render_mode="human" if render else None)
    env.use_mpc = True
    env.mpc_mode = "hierarchical"  # RL selects waypoint, MPC executes
    env.occupancy_ratio = occupancy
    
    # Load trained model
    if not os.path.exists(model_path):
        print(f"\n❌ Model not found: {model_path}")
        return
    
    print(f"\n✓ Loading model from: {os.path.basename(model_path)}")
    try:
        model = PPO.load(model_path)
        print("✓ Model loaded")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test configurations - rotate through parking sections
    test_configs = [
        {"section": "Upper", "name": "Upper-1"},
        {"section": "Left", "name": "Left-1"},
        {"section": "Middle", "name": "Middle-1"},
        {"section": "Right", "name": "Right-1"},
    ]
    
    # Repeat if more episodes requested
    test_configs = (test_configs * ((num_episodes // 4) + 1))[:num_episodes]
    
    results = []
    max_steps = 500
    start_time = time.time()
    
    print("\n" + "="*80)
    print("TESTING TRAINED HRL MODEL")
    print("="*80)
    print(f"Model:      {os.path.basename(model_path)}")
    print(f"Occupancy:  {occupancy:.0%}")
    print(f"Episodes:   {num_episodes}")
    print(f"Render:     {'Yes' if render else 'No'}")
    print("="*80 + "\n")
    
    # Run test episodes
    for ep, config in enumerate(test_configs, 1):
        env.force_section = config["section"]
        
        obs, info = env.reset()
        terminated = False
        truncated = False
        episode_reward = 0.0
        step = 0
        waypoints_chosen = []
        
        # Run episode
        while not (terminated or truncated) and step < max_steps:
            # Use trained model to select waypoint
            action, _states = model.predict(obs, deterministic=True)
            roi_idx = int(np.atleast_1d(action)[0])
            waypoints_chosen.append(roi_idx)

            # Live ROI visibility in console (throttled to avoid spam)
            if step == 0 or step % 25 == 0:
                print(f"      step {step:3d} -> ROI R{roi_idx}")
            
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            
            if render:
                time.sleep(0.01)
        
        success = info.get('is_success', False)
        proximity_cost = info.get('proximity_cost', 0)
        
        status = "✓ PARKED" if success else "✗ FAILED"
        
        print(f"[{ep:2d}/{num_episodes}] {config['name']:12s} | {status:10s} | "
              f"Steps: {step:3d} | Reward: {episode_reward:8.2f} | Cost: {proximity_cost:.4f}")

        if waypoints_chosen:
            counts = Counter(waypoints_chosen)
            top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            top_text = ", ".join([f"R{roi}:{cnt}" for roi, cnt in top])
            print(f"      ROI usage (top): {top_text}")
        
        results.append({
            'name': config['name'],
            'section': config['section'],
            'success': success,
            'steps': step,
            'reward': episode_reward,
            'cost': proximity_cost,
            'waypoints': waypoints_chosen
        })
    
    # Calculate statistics
    successes = sum(1 for r in results if r['success'])
    success_rate = 100 * successes / len(results)
    avg_reward = np.mean([r['reward'] for r in results])
    avg_cost = np.mean([r['cost'] for r in results])
    avg_steps = np.mean([r['steps'] for r in results])
    elapsed = time.time() - start_time
    
    # Print summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Success Rate:   {successes}/{len(results)} ({success_rate:.1f}%)")
    print(f"Avg Reward:     {avg_reward:.2f}")
    print(f"Avg Cost:       {avg_cost:.4f}")
    print(f"Avg Steps:      {avg_steps:.0f}")
    print(f"Total Time:     {elapsed:.1f}s")
    print("="*80 + "\n")
    
    # Verdict
    if success_rate >= 80:
        print("✓ EXCELLENT! Model performs very well!")
    elif success_rate >= 60:
        print("✓ GOOD! Model is performing reasonably.")
    elif success_rate >= 40:
        print("⚠ FAIR! Model needs more training.")
    else:
        print("✗ POOR! Model needs significant improvement.")
    
    env.close()
    print("\n✓ Testing complete\n")


def main():
    """Main interactive workflow."""
    print("\n" + "="*80)
    print("TRAINED HRL MODEL EVALUATION")
    print("="*80)
    
    # Select model
    model_path = select_model()
    if not model_path:
        return
    
    # Select occupancy
    occupancy = select_occupancy()
    
    # Select episodes
    num_episodes = select_episodes()
    
    # Select rendering
    render = select_render()
    
    # Run tests
    print("\n" + "="*80)
    print("STARTING EVALUATION...")
    print("="*80)
    test_trained_model(model_path, occupancy, num_episodes, render)
    
    # Ask to test another
    while True:
        again = input("Test another model? (y/n): ").strip().lower()
        if again == 'y':
            print("\n")
            main()
            break
        elif again == 'n':
            print("\n👋 Goodbye!\n")
            break
        else:
            print("Enter 'y' or 'n'")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Test HRL (Hierarchical RL) Mode:
- RL selects discrete waypoint (0-5)
- MPC executes the waypoint trajectory
- No training needed - just verify the architecture works
"""

import gymnasium as gym
import numpy as np
import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env import ParkingPPOEnv
import time

def test_hrl():
    """Test HRL mode with random waypoint selection."""
    
    # 1. Create environment
    env = ParkingPPOEnv(render_mode="human")
    
    # ===== HRL MODE SETTINGS =====
    env.use_mpc = True
    env.mpc_mode = "hierarchical"  # RL planner + MPC executor
    env.occupancy_ratio = 0.8
    # =============================
    
    print("\n" + "="*80)
    print("HRL MODE TEST (RL Planner + MPC Executor)")
    print("="*80)
    print(f"Config: mode={env.mpc_mode}, MPC={env.use_mpc}, occupancy={env.occupancy_ratio:.0%}")
    print(f"Action space: Discrete(6 waypoints)")
    print(f"Testing autonomous HRL execution...\n")
    
    # 2. Test configurations
    test_configs = [
        {"section": "Left", "name": "HRL-Left-1"},
        {"section": "Right", "name": "HRL-Right-1"},
        {"section": "Middle", "name": "HRL-Middle-1"},
        {"section": "Upper", "name": "HRL-Upper-1"},
    ]
    
    results = {}
    
    for ep, config in enumerate(test_configs):
        env.force_section = config["section"]
        
        obs, info = env.reset()
        terminated = False
        truncated = False
        episode_reward = 0
        step = 0
        waypoint_sequence = []
        
        print(f"\n[Test {ep + 1}/{len(test_configs)}] {config['name']}")
        print(f"  Section: {config['section']}")
        
        max_steps = 300
        while not (terminated or truncated) and step < max_steps:
            # Random waypoint selection (0-5)
            action = np.random.randint(0, 6)
            waypoint_sequence.append(action)
            
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            time.sleep(0.02)
        
        success = info.get('is_success', False)
        
        waypoint_names = {
            0: "Back", 1: "Back-L", 2: "Back-R", 
            3: "Fwd", 4: "Fwd-L", 5: "Fwd-R"
        }
        waypoint_seq_display = " → ".join([waypoint_names[w] for w in waypoint_sequence[:10]])
        if len(waypoint_sequence) > 10:
            waypoint_seq_display += " ..."
        
        print(f"  Waypoints: {waypoint_seq_display}")
        print(f"  Result: {step} steps, Reward: {episode_reward:.2f}")
        print(f"  Status: {'✓ SUCCESS' if success else '✗ FAILED'}")
        
        results[config['name']] = {
            'section': config['section'],
            'steps': step,
            'reward': episode_reward,
            'success': success
        }
    
    # 3. Summary
    print("\n" + "="*80)
    print("HRL TEST SUMMARY")
    print("="*80)
    
    successes = sum(1 for r in results.values() if r['success'])
    total = len(results)
    
    print(f"\nSuccess Rate: {successes}/{total} ({100*successes/total:.0f}%)\n")
    
    print(f"{'Test Name':<18} {'Section':<10} {'Steps':<6} {'Reward':<10} {'Status':<10}")
    print("-" * 60)
    for test_name, result in results.items():
        status = "✓ Pass" if result['success'] else "✗ Fail"
        print(f"{test_name:<18} {result['section']:<10} {result['steps']:<6} {result['reward']:<10.2f} {status:<10}")
    
    # 4. Verdict
    print("\n" + "="*80)
    if successes >= total * 0.5:
        print("✓ HRL ARCHITECTURE WORKS!")
        print("  Ready to train RL agent for waypoint selection.")
    else:
        print("✗ HRL NEEDS DEBUGGING")
        print("  Check MPC trajectory generation or waypoint distances.")
    print("="*80)
    
    env.close()


if __name__ == "__main__":
    test_hrl()

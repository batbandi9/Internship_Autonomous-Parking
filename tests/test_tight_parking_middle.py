#!/usr/bin/env python3
"""
Test MIDDLE section parking with correct orientations
- Test middle section with proper angles (0 and π)
- MIDDLE: Target with 1 car above and 1 below at proper angles
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env import ParkingPPOEnv
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt

def test_middle_section(model):
    """Test MIDDLE section parking with 1 car above, 1 car below target"""
    env = ParkingPPOEnv(render_mode="human")
    env.use_hierarchical_control = True
    env.occupancy_ratio = 0.0
    
    obs, info = env.reset()
    
    # Find MIDDLE section spots from actual environment - sorted by Y position
    middle_spots = sorted([(x, y, a) for x, y, a in env.parking_spots if env._get_section_name(x, y) == "Middle"], 
                         key=lambda s: s[1])  # Sort by Y position
    print(f"Found {len(middle_spots)} MIDDLE section spots")
    print("Middle spots (sorted by Y):")
    for i, (x, y, a) in enumerate(middle_spots):
        print(f"  [{i}] ({x:.0f}, {y:.0f}) | Angle: {a:.2f}")
    
    # Pick target from middle section (pick one in the middle)
    target_idx = 2  # Pick spot at index 2 (ensures we have spots above and below)
    if target_idx < len(middle_spots):
        target_x, target_y, target_angle = middle_spots[target_idx]
        print(f"\n✅ Target spot [idx {target_idx}]: ({target_x:.0f}, {target_y:.0f}) | Angle: {target_angle:.2f}")
    else:
        print("Not enough middle spots!")
        env.close()
        return False
    
    # Build obstacles
    obstacles = []
    
    # ALWAYS add flanking cars - use sorted spots above and below by Y
    if target_idx > 0:
        ox, oy, oa = middle_spots[target_idx - 1]
        obstacles.append((ox, oy, oa))  # Car above (smaller Y)
        print(f"Obstacle ABOVE [idx {target_idx-1}]: ({ox:.0f}, {oy:.0f}) | Angle: {oa:.2f}")
    
    if target_idx < len(middle_spots) - 1:
        ox, oy, oa = middle_spots[target_idx + 1]
        obstacles.append((ox, oy, oa))  # Car below (larger Y)
        print(f"Obstacle BELOW [idx {target_idx+1}]: ({ox:.0f}, {oy:.0f}) | Angle: {oa:.2f}")
    
    # Fill LEFT section with correct orientations
    for x, y, a in env.parking_spots:
        section = env._get_section_name(x, y)
        if section == "Left":
            obstacles.append((x, y, a))
    
    # Fill RIGHT section with correct orientations
    for x, y, a in env.parking_spots:
        section = env._get_section_name(x, y)
        if section == "Right":
            obstacles.append((x, y, a))
    
    env.target_x, env.target_y, env.target_angle = target_x, target_y, target_angle
    env.obstacles = obstacles
    
    # Spawn from the right side at the same Y as target (horizontal approach)
    env.car_x, env.car_y = 850, target_y
    env.car_angle = 0.0
    env.car_speed = 0.0
    
    print(f"\n{'='*70}")
    print(f"🎯 MIDDLE SECTION PARKING TEST")
    print(f"Target spot: ({target_x:.0f}, {target_y:.0f}) | Angle: {target_angle:.2f}")
    print(f"Ego start: ({env.car_x:.0f}, {env.car_y:.0f})")
    print(f"Obstacles: {len(obstacles)} (2 flanking in MIDDLE + LEFT + RIGHT sections)")
    print(f"{'='*70}\n")
    
    max_steps = 500
    collision_step = None
    
    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Check for collision
        if info.get('hit_obstacle', False) and collision_step is None:
            collision_step = step
        
        if step % 100 == 0:
            dist_to_target = np.sqrt((env.car_x - target_x)**2 + (env.car_y - target_y)**2)
            shield_active = env.last_mpc_metrics.get('shield_active', False)
            print(f"Step {step:3d}: pos=({env.car_x:6.0f},{env.car_y:6.0f}), "
                  f"dist={dist_to_target:6.1f}, shield={'ON ' if shield_active else 'OFF'}")
        
        if terminated or truncated:
            break
    
    dist = np.sqrt((env.car_x - target_x)**2 + (env.car_y - target_y)**2)
    print(f"\n✅ RESULT:")
    print(f"Final pos: ({env.car_x:.0f}, {env.car_y:.0f}), Distance: {dist:.1f}")
    print(f"Success: {info['is_success']}, Hit obstacle: {info['hit_obstacle']}")
    if collision_step:
        print(f"⚠️  Collision at step: {collision_step}")
    print()
    
    env.close()
    return info['is_success']

if __name__ == "__main__":
    # Load the trained model
    model_path = "ppo_curriculum_logs_MPC17/Phase1_Basic/best_model.zip"
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Available models:")
        if os.path.exists("ppo_curriculum_logs_MPC17"):
            print(os.listdir("ppo_curriculum_logs_MPC17"))
        exit(1)
    
    print(f"Loading model: {model_path}\n")
    model = PPO.load(model_path)
    
    success = test_middle_section(model)
    
    if success:
        print("🎉 MIDDLE SECTION PARKING SUCCESS!")
    else:
        print("❌ MIDDLE SECTION PARKING FAILED!")

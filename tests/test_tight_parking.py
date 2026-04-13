#!/usr/bin/env python3
"""
Test 4 parking sections with obstacle avoidance
- Always fill Middle section when testing other sections
- Spawn from RIGHT side so agent must navigate around obstacles
- Test obstacle avoidance capability
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env import ParkingPPOEnv
from stable_baselines3 import PPO
import numpy as np

def test_section(section_name, target_idx, env_with_spots, model, fill_middle=True):
    """Test parking at a specific spot with actual environment obstacles"""
    env = ParkingPPOEnv(render_mode="human")
    env.use_hierarchical_control = True
    env.occupancy_ratio = 0.0
    
    obs, info = env.reset()
    
    # Get target spot from actual parking spots
    target_x, target_y, target_angle = env_with_spots.parking_spots[target_idx]
    
    # Build obstacle list from actual parking spots
    obstacles = []
    
    # ALWAYS fill Middle section from actual spots
    if fill_middle:
        for i in range(len(env_with_spots.parking_spots)):
            ox, oy, _ = env_with_spots.parking_spots[i]
            section_name_check = env_with_spots._get_section_name(ox, oy)
            if section_name_check == "Middle" and i != target_idx:
                obstacles.append((ox, oy, 0.0))
    
    # Add all other non-Middle spots as obstacles too
    for i, (ox, oy, _) in enumerate(env_with_spots.parking_spots):
        if i != target_idx:
            section = env_with_spots._get_section_name(ox, oy)
            if section != "Middle":
                obstacles.append((ox, oy, 0.0))
    
    env.target_x, env.target_y, env.target_angle = target_x, target_y, target_angle
    env.obstacles = obstacles
    
    # Spawn from right side area
    env.car_x, env.car_y = 850, 350
    env.car_angle = 0.0
    env.car_speed = 0.0
    
    print(f"\n{'='*70}")
    print(f"🎯 {section_name}")
    print(f"Target spot: ({target_x:.0f}, {target_y:.0f}) | Angle: {target_angle:.2f}")
    print(f"Ego start: (850, 350)")
    print(f"Obstacles: {len(obstacles)} (from environment)")
    print(f"{'='*70}\n")
    
    max_steps = 500
    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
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
    print(f"Success: {info['is_success']}, Hit obstacle: {info['hit_obstacle']}\n")
    
    env.close()
    return info['is_success']

def test_all_sections():
    """Test each section with real parking spots"""
    
    # Load Phase1_Basic
    model_path = "ppo_curriculum_logs_MPC17/Phase1_Basic/best_model.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    print(f"Loading model: {model_path}\n")
    model = PPO.load(model_path)
    
    # Create env to get parking spots
    env_temp = ParkingPPOEnv(render_mode=None)
    env_temp.reset()
    
    # Test indices (assuming 10 spots per section: Upper 0-9, Left 10-19, Middle 20-29, Right 30-39)
    # But actual order depends on _generate_parking_lot()
    # For now, test spots from each section
    test_cases = [
        ("UPPER - Spot 0", 0),
        ("UPPER - Spot 5", 5),
        ("LEFT - Spot 10", 10),
        ("LEFT - Spot 15", 15),
        ("MIDDLE - Spot 20", 20),
        ("MIDDLE - Spot 25", 25),
        ("RIGHT - Spot 30", 30),
        ("RIGHT - Spot 35", 35),
    ]
    
    results = {}
    for test_name, spot_idx in test_cases:
        if spot_idx < len(env_temp.parking_spots):
            success = test_section(test_name, spot_idx, env_temp, model, fill_middle=True)
            results[test_name] = success
    
    env_temp.close()
    
    # Summary
    print(f"\n{'='*70}")
    print("📊 SUMMARY")
    print(f"{'='*70}")
    for test_name, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{test_name:40s} → {status}")

if __name__ == "__main__":
    test_all_sections()

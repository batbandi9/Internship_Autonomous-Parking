#!/usr/bin/env python3
import numpy as np
import sys
import os

# Adjust path to find your src folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.mpc_controller import MPCController

def test_mpc_logic():
    print("="*60)
    print("🚗 MPC LOGIC CHECK: Can it dodge a wall?")
    print("="*60)

    # 1. Setup MPC (Horizon 30 = 3 seconds lookahead)
    mpc = MPCController(dt=0.1, horizon=30)
    
    # 2. Setup Scenario
    # Start: (0,0) facing East
    current_state = np.array([0.0, 0.0, 0.0, 0.0]) # x, y, theta, v
    
    # Target: (20,0) - Straight ahead
    # Reference Trajectory: A straight line from 0 to 20
    ref_traj = np.zeros((31, 4))
    for i in range(31):
        ref_traj[i, 0] = i * (20/30) # Linearly interpolate x
        ref_traj[i, 3] = 2.0         # Target speed 2 m/s

    # OBSTACLE: (10, 0) - Directly in the path!
    # If MPC ignores this, it will drive straight through.
    obstacles = [(10.0, 0.0, 2.0)] # x, y, radius
    mpc.set_obstacles(obstacles)

    print(f"Start: (0,0) -> Target: (20,0)")
    print(f"Obstacle at: (10,0) Radius: 2.0m")
    print("-" * 60)

    # 3. Run Simulation Loop
    for t in range(20): # Run for 2 seconds (20 steps)
        # Get Control
        steer, accel = mpc.compute_control(current_state, ref_traj)
        
        # Physics Update (Simple Bicycle)
        v = current_state[3]
        theta = current_state[2]
        dt = 0.1
        L = 4.0
        
        current_state[0] += v * np.cos(theta) * dt
        current_state[1] += v * np.sin(theta) * dt
        current_state[2] += (v / L) * np.tan(steer) * dt
        current_state[3] += accel * dt
        
        # Check Safety
        dist_to_obs = np.sqrt((current_state[0] - 10)**2 + (current_state[1] - 0)**2)
        
        # VISUALIZATION
        # If steer != 0, it is dodging!
        status = "DRIVING STRAIGHT"
        if abs(steer) > 0.05: status = "🐍 DODGING!" 
        
        print(f"T={t*0.1:.1f}s | Pos: ({current_state[0]:.2f}, {current_state[1]:.2f}) | Steer: {steer:.3f} | Dist to Obs: {dist_to_obs:.2f}m | {status}")

        if dist_to_obs < 1.0:
            print("\n❌ CRASHED! MPC failed to dodge.")
            return False

    # Check if it moved sideways (Y should not be 0.0 if it dodged)
    if abs(current_state[1]) > 0.5:
        print("\n✅ SUCCESS: Car steered sideways to avoid collision.")
        return True
    else:
        print("\n⚠️  WARNING: Car drove straight. Did it stop? Or drive through?")
        return False

if __name__ == "__main__":
    test_mpc_logic()
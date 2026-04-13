#!/usr/bin/env python3
"""
Test LEFT section parking with correct orientations
- Fill Middle section with proper angles (0 and π)
- LEFT: Target with 1 car above and 1 below at proper angles
"""

import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env import ParkingPPOEnv
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt

def test_left_section(model):
    """Test LEFT section parking with 1 car above, 1 car below target"""
    env = ParkingPPOEnv(render_mode="human")
    env.use_hierarchical_control = True
    env.occupancy_ratio = 0.0
    
    obs, info = env.reset()
    
    # Get LEFT section target spot (first spot in LEFT section)
    target_x, target_y, target_angle = env.parking_spots[15]  # LEFT starts at index 10
    print(f"Target spot: ({target_x:.0f}, {target_y:.0f}) | Angle: {target_angle:.2f}")
    
    # Build obstacles
    obstacles = []
    
    # Fill MIDDLE section with correct orientations
    for i in range(len(env.parking_spots)):
        ox, oy, oangle = env.parking_spots[i]
        section = env._get_section_name(ox, oy)
        if section == "Middle":
            obstacles.append((ox, oy, oangle))
    
    # Add flanking cars (1 above, 1 below) from LEFT section with correct angle
    left_angle = -3*np.pi/4  # LEFT spots angle
    spacing = 42
    
    obstacles.append((target_x, target_y - spacing, left_angle))  # Car above
    obstacles.append((target_x, target_y + spacing, left_angle))  # Car below
    
    env.target_x, env.target_y, env.target_angle = target_x, target_y, target_angle
    env.obstacles = obstacles
    
    # Spawn from right side
    env.car_x, env.car_y = 850, 350
    env.car_angle = np.pi # Facing left towards target
    env.car_speed = 0.0
    
    print(f"\n{'='*70}")
    print(f"🎯 LEFT SECTION TEST")
    print(f"Target spot: ({target_x:.0f}, {target_y:.0f}) | Angle: {target_angle:.2f}")
    print(f"Flanking cars above/below at angle {left_angle:.2f}")
    print(f"Ego start: (850, 350)")
    print(f"Obstacles: {len(obstacles)}")
    print(f"{'='*70}\n")
    
    # Data logging ✅ NEW
    data = {
        "steps": [],
        "costs": [],
        "positions": [],
        "velocities": [],
        "mpc_predictions": [],
        "obstacles": obstacles  # Store obstacle positions for plotting
    }
    
    max_steps = 500
    sample_interval = 10  # Log every 50 steps
    pixels_per_meter = env.pixels_per_meter  # Get scaling factor (10)
    
    for step in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        
        # Log data every sample_interval steps ✅ NEW (BEFORE env.step to sync with MPC trajectory)
        if step % sample_interval == 0:
            data["steps"].append(step)
            data["positions"].append([env.car_x, env.car_y])
            data["velocities"].append(env.car_speed)
            
            if hasattr(env.safety_shield, 'last_cost'):
                data["costs"].append(env.safety_shield.last_cost)
                
                if env.safety_shield.X_sol is not None:
                    N = env.safety_shield.horizon
                    X_traj = env.safety_shield.X_sol.reshape((N + 1, 4))
                    # ⭐ CRITICAL: Convert MPC predictions from METERS to PIXELS
                    X_traj_px = X_traj.copy()
                    X_traj_px[:, 0] *= pixels_per_meter  # X position: meters -> pixels
                    X_traj_px[:, 1] *= pixels_per_meter  # Y position: meters -> pixels
                    # theta and v stay the same (angle is unitless, v is m/s)
                    data["mpc_predictions"].append(X_traj_px)
                else:
                    data["mpc_predictions"].append(None)
            else:
                data["costs"].append(0.0)
                data["mpc_predictions"].append(None)
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % 100 == 0:
            dist_to_target = np.sqrt((env.car_x - target_x)**2 + (env.car_y - target_y)**2)
            shield_active = env.last_mpc_metrics.get('shield_active', False)
            cost_val = data["costs"][-1] if data["costs"] else 0.0
            print(f"Step {step:3d}: pos=({env.car_x:6.0f},{env.car_y:6.0f}), "
                  f"dist={dist_to_target:6.1f}, cost={cost_val:8.2f}, shield={'ON ' if shield_active else 'OFF'}")
        
        if terminated or truncated:
            break
    
    dist = np.sqrt((env.car_x - target_x)**2 + (env.car_y - target_y)**2)
    print(f"\n✅ RESULT:")
    print(f"Final pos: ({env.car_x:.0f}, {env.car_y:.0f}), Distance: {dist:.1f}")
    print(f"Success: {info['is_success']}, Hit obstacle: {info['hit_obstacle']}\n")
    
    # Plot results ✅ NEW
    plot_monitoring(data, (target_x, target_y), env.car_radius)
    
    env.close()
    return info['is_success']

def plot_monitoring(data, target_spot, car_radius):
    """Plot MPC monitoring data: cost, trajectory, velocity, predictions, and obstacles."""
    
    if not data["steps"]:
        print("⚠️ No data collected for plotting")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Ego trajectory + target
    ax = axes[0, 0]
    positions = np.array(data["positions"])
    ax.plot(positions[:, 0], positions[:, 1], 'b-o', linewidth=2, markersize=6, label='Ego path')
    
    # Draw obstacles as circles with safety radius
    for obs_x, obs_y, obs_angle in data["obstacles"]:
        circle = plt.Circle((obs_x, obs_y), car_radius, color='red', fill=False, linewidth=2.5, linestyle='--', alpha=0.8, label='Obstacle zone')
        ax.add_patch(circle)
        ax.plot(obs_x, obs_y, 'rx', markersize=10, markeredgewidth=2.5)  # Center marker
    
    ax.plot(target_spot[0], target_spot[1], 'r*', markersize=25, label='Target', zorder=5)
    ax.set_xlabel('X (pixels)', fontsize=11)
    ax.set_ylabel('Y (pixels)', fontsize=11)
    ax.set_title('Vehicle Trajectory + Obstacles Detected', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    # Plot 2: Cost over time (log scale)
    ax = axes[0, 1]
    costs = np.array(data["costs"])
    ax.semilogy(data["steps"], np.maximum(costs, 1e-6), 'r-o', linewidth=2, markersize=6)
    ax.set_xlabel('Step', fontsize=11)
    ax.set_ylabel('Cost (log scale)', fontsize=11)
    ax.set_title('MPC Optimization Cost', fontsize=12, fontweight='bold')
    ax.grid(True, which='both', alpha=0.3)
    
    # Plot 3: Velocity over time
    ax = axes[1, 0]
    velocities = np.array(data["velocities"])
    ax.plot(data["steps"], velocities, 'g-o', linewidth=2, markersize=6)
    ax.set_xlabel('Step', fontsize=11)
    ax.set_ylabel('Velocity (m/s)', fontsize=11)
    ax.set_title('Vehicle Velocity', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # Plot 4: MPC predicted trajectories
    ax = axes[1, 1]
    colors = plt.cm.cool(np.linspace(0, 1, len(data["mpc_predictions"])))
    
    for i, (step, traj) in enumerate(zip(data["steps"], data["mpc_predictions"])):
        if traj is not None:
            ax.plot(traj[:, 0], traj[:, 1], color=colors[i], alpha=0.5, 
                   linewidth=1.5, label=f'Step {step}')
    
    # Draw obstacles as circles
    for obs_x, obs_y, obs_angle in data["obstacles"]:
        circle = plt.Circle((obs_x, obs_y), car_radius, color='red', fill=False, linewidth=2.5, linestyle='--', alpha=0.8)
        ax.add_patch(circle)
        ax.plot(obs_x, obs_y, 'rx', markersize=8, markeredgewidth=2)
    
    ax.plot(target_spot[0], target_spot[1], 'r*', markersize=25, label='Target', zorder=5)
    ax.set_xlabel('X (pixels)', fontsize=11)
    ax.set_ylabel('Y (pixels)', fontsize=11)
    ax.set_title('MPC Predicted Trajectories + Obstacles', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    plt.tight_layout()
    plot_path = 'mpc_monitoring.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Plot saved: {plot_path}")
    
    # Create additional detailed plots for clarity
    plot_trajectory_with_obstacles(data, target_spot, car_radius)
    plot_mpc_predictions_spatial(data, target_spot, car_radius)
    plot_individual_predictions(data, target_spot, car_radius)  # 10 separate PNGs
    
    # Try to show if possible, but don't fail if it can't
    try:
        plt.show()
    except:
        pass

def plot_trajectory_with_obstacles(data, target_spot, car_radius):
    """Large, detailed trajectory plot with obstacle zones."""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    positions = np.array(data["positions"])
    
    # Plot vehicle path
    ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=3, label='Vehicle path', zorder=3)
    ax.plot(positions[:, 0], positions[:, 1], 'bo', markersize=8, zorder=3)
    
    # Plot obstacles with safety zones
    for i, (obs_x, obs_y, obs_angle) in enumerate(data["obstacles"]):
        circle = plt.Circle((obs_x, obs_y), car_radius, color='red', fill=True, 
                           facecolor='red', alpha=0.2, linewidth=3, linestyle='-')
        ax.add_patch(circle)
        ax.plot(obs_x, obs_y, 'rx', markersize=15, markeredgewidth=3, zorder=5, label=f'Obstacle {i+1}' if i == 0 else '')
    
    # Plot target
    ax.plot(target_spot[0], target_spot[1], 'g*', markersize=40, label='Target parking spot', zorder=6)
    
    # Start and end points
    ax.plot(positions[0, 0], positions[0, 1], 'go', markersize=15, label='Start', zorder=6)
    ax.plot(positions[-1, 0], positions[-1, 1], 'rs', markersize=15, label='End', zorder=6)
    
    ax.set_xlabel('X (pixels)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Y (pixels)', fontsize=13, fontweight='bold')
    ax.set_title('Vehicle Trajectory with Obstacle Detection', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    plt.tight_layout()
    plt.savefig('trajectory_with_obstacles.png', dpi=150, bbox_inches='tight')
    print(f"✅ Trajectory plot saved: trajectory_with_obstacles.png")
    plt.close()

def plot_mpc_predictions_spatial(data, target_spot, car_radius):
    """Spatial plot showing all MPC predictions and obstacles."""
    fig, ax = plt.subplots(figsize=(14, 10))
    
    positions = np.array(data["positions"])
    colors = plt.cm.cool(np.linspace(0, 1, len(data["mpc_predictions"])))
    
    # Plot all MPC predictions with different colors
    for i, (step, traj, cost) in enumerate(zip(data["steps"], data["mpc_predictions"], data["costs"])):
        if traj is not None:
            ax.plot(traj[:, 0], traj[:, 1], color=colors[i], linewidth=2, alpha=0.7, 
                   label=f'Step {step} (cost: {cost:.0f})')
    
    # Plot actual vehicle path
    ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=3, alpha=0.8, label='Actual path', zorder=4)
    
    # Plot obstacles with safety zones
    for i, (obs_x, obs_y, obs_angle) in enumerate(data["obstacles"]):
        circle = plt.Circle((obs_x, obs_y), car_radius, color='red', fill=True, 
                           facecolor='red', alpha=0.15, linewidth=3, linestyle='--')
        ax.add_patch(circle)
        ax.plot(obs_x, obs_y, 'rx', markersize=15, markeredgewidth=3, zorder=5)
    
    # Plot target
    ax.plot(target_spot[0], target_spot[1], 'g*', markersize=40, label='Target', zorder=6)
    
    ax.set_xlabel('X (pixels)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Y (pixels)', fontsize=13, fontweight='bold')
    ax.set_title('All MPC Predictions Overlaid (with Obstacles)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, loc='best', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    plt.tight_layout()
    plt.savefig('mpc_predictions_all.png', dpi=150, bbox_inches='tight')
    print(f"✅ MPC predictions plot saved: mpc_predictions_all.png")
    plt.close()

def plot_individual_predictions(data, target_spot, car_radius):
    """Create 10 separate PNG files, one for each MPC prediction with obstacle detection."""
    
    # Find valid predictions (non-None)
    valid_indices = [i for i, traj in enumerate(data["mpc_predictions"]) if traj is not None]
    
    if len(valid_indices) == 0:
        print("⚠️ No valid MPC predictions to plot")
        return
    
    # Select 10 evenly spaced predictions
    if len(valid_indices) <= 10:
        selected_indices = valid_indices
    else:
        step_size = len(valid_indices) // 10
        selected_indices = valid_indices[::step_size][:10]
    
    print(f"\n📊 Generating 10 individual prediction plots...")
    
    for plot_num, data_idx in enumerate(selected_indices, 1):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        traj = data["mpc_predictions"][data_idx]
        step = data["steps"][data_idx]
        cost = data["costs"][data_idx]
        current_pos = data["positions"][data_idx]
        
        # Plot current vehicle position
        ax.plot(current_pos[0], current_pos[1], 'bo', markersize=20, label='Current position', zorder=5, markeredgewidth=2)
        
        # Plot predicted trajectory (red line with dots)
        ax.plot(traj[:, 0], traj[:, 1], 'r-o', linewidth=3, markersize=10, label='20-step prediction', zorder=4, alpha=0.9)
        
        # Draw dotted line from current position to prediction start (S0)
        ax.plot([current_pos[0], traj[0, 0]], [current_pos[1], traj[0, 1]], 'k--', linewidth=2.5, 
               label='Connection to prediction', zorder=3, alpha=0.7)
        
        # Mark start and end of prediction
        ax.plot(traj[0, 0], traj[0, 1], 'gs', markersize=15, label='S0 (prediction start)', zorder=6, markeredgewidth=2)
        ax.plot(traj[-1, 0], traj[-1, 1], 'r^', markersize=15, label='S20 (prediction end)', zorder=6, markeredgewidth=2)
        
        # Add step markers (0, 5, 10, 15, 20) along the trajectory
        for step_idx in [0, 5, 10, 15, 20]:
            if step_idx < len(traj):
                ax.text(traj[step_idx, 0], traj[step_idx, 1], f'{step_idx}', 
                       fontsize=9, ha='center', va='center', fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                       zorder=7)
        
        # Plot obstacles with safety zones
        for i, (obs_x, obs_y, obs_angle) in enumerate(data["obstacles"]):
            circle = plt.Circle((obs_x, obs_y), car_radius, color='red', fill=True, 
                               facecolor='red', alpha=0.2, linewidth=3, linestyle='-')
            ax.add_patch(circle)
            ax.plot(obs_x, obs_y, 'rx', markersize=18, markeredgewidth=3, zorder=5, 
                   label=f'Obstacle {i+1}' if i == 0 else '')
        
        # Plot target
        ax.plot(target_spot[0], target_spot[1], 'g*', markersize=50, label='Target parking', zorder=6, markeredgewidth=2)
        
        ax.set_xlabel('X (pixels)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Y (pixels)', fontsize=13, fontweight='bold')
        ax.set_title(f'MPC Prediction #{plot_num} | Episode Step {step} | Cost: {cost:.2f}', 
                    fontsize=15, fontweight='bold')
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        
        plt.tight_layout()
        filename = f'mpc_prediction_{plot_num:02d}_step_{step}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  ✅ {filename} saved")
        plt.close()
    
    print(f"✅ All 10 prediction plots generated!\n")

def plot_selected_predictions(data, target_spot):
    """Plot 10 selected MPC predictions in individual subplots with step markers."""
    
    # Find valid predictions (non-None)
    valid_indices = [i for i, traj in enumerate(data["mpc_predictions"]) if traj is not None]
    
    if len(valid_indices) == 0:
        print("⚠️ No valid MPC predictions to plot")
        return
    
    # Select 10 evenly spaced predictions
    if len(valid_indices) <= 10:
        selected_indices = valid_indices
    else:
        step_size = len(valid_indices) // 10
        selected_indices = valid_indices[::step_size][:10]
    
    # Calculate global axis limits from all selected trajectories - TIGHT ZOOM
    all_x = []
    all_y = []
    for data_idx in selected_indices:
        traj = data["mpc_predictions"][data_idx]
        if traj is not None:
            all_x.extend(traj[:, 0])
            all_y.extend(traj[:, 1])
    all_x.extend([data["positions"][i][0] for i in selected_indices])
    all_y.extend([data["positions"][i][1] for i in selected_indices])
    all_x.append(target_spot[0])
    all_y.append(target_spot[1])
    
    # Tight zoom with only 10 pixel margin to see movements clearly
    x_min, x_max = 0, 1000
    y_min, y_max = 0, 800
    
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flatten()
    
    # Plot each selected prediction
    for plot_idx, data_idx in enumerate(selected_indices):
        ax = axes[plot_idx]
        traj = data["mpc_predictions"][data_idx]
        step = data["steps"][data_idx]
        pos = data["positions"][data_idx]
        cost = data["costs"][data_idx]
        
        # Plot current position
        ax.plot(pos[0], pos[1], 'bo', markersize=12, label='Current pos', zorder=5)
        
        # Plot predicted trajectory with larger markers
        ax.plot(traj[:, 0], traj[:, 1], 'r-o', linewidth=3, markersize=8, 
               label='Predicted 20-step', alpha=0.9, zorder=3)
        
        # Add step markers (0, 5, 10, 15, 20) along the trajectory
        for step_idx in [0, 5, 10, 15, 20]:
            if step_idx < len(traj):
                ax.text(traj[step_idx, 0], traj[step_idx, 1], f'S{step_idx}', 
                       fontsize=7, ha='center', va='center', 
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7),
                       zorder=6)
        
        # Mark start and end of prediction
        ax.plot(traj[0, 0], traj[0, 1], 'gs', markersize=12, label='Pred start', zorder=4)
        ax.plot(traj[-1, 0], traj[-1, 1], 'r^', markersize=12, label='Pred end', zorder=4)
        
        # Plot target
        ax.plot(target_spot[0], target_spot[1], 'y*', markersize=30, label='Target', zorder=2)
        
        ax.set_xlabel('X (px)', fontsize=9)
        ax.set_ylabel('Y (px)', fontsize=9)
        ax.set_title(f'Step {step} | Cost: {cost:.2f}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # FIXED AXIS LIMITS for all subplots
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

        ax.set_aspect('equal')
        
        if plot_idx == 0:
            ax.legend(fontsize=8, loc='best')
    
    # Hide unused subplots
    for plot_idx in range(len(selected_indices), 10):
        axes[plot_idx].axis('off')
    
    plt.suptitle('Selected MPC Predictions (20-step lookahead) - Steps marked 0→20', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plot_path = 'mpc_predictions_selected.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"✅ Predictions plot saved: {plot_path}")
    
    try:
        plt.show()
    except:
        pass


def test_all_sections():
    """Test LEFT section scenario"""
    
    # Load Phase1_Basic
    model_path = "ppo_curriculum_logs_MPC17/Phase1_Basic/best_model.zip"
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    print(f"Loading model: {model_path}\n")
    model = PPO.load(model_path)
    
    success = test_left_section(model)
    
    # Summary
    print(f"\n{'='*70}")
    print("📊 SUMMARY")
    print(f"{'='*70}")
    status = "✅ SUCCESS" if success else "❌ FAILED"
    print(f"LEFT SECTION TEST → {status}")

if __name__ == "__main__":
    test_all_sections()

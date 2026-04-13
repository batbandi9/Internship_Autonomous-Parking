#!/usr/bin/env python3
"""
Curriculum Training for Parking Agent
Phase 1: Train on each section sequentially (Upper -> Left -> Middle -> Right)
Phase 2: Mix all sections with increasing difficulty
"""

import os
import sys
import numpy as np
from pathlib import Path

# Add parent directories to path to allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import EvalCallback
from gymnasium.wrappers import RecordEpisodeStatistics
 
from src.env import ParkingPPOEnv

# === CONFIG ===
LOG_DIR = "ppo_curriculum_logs_TEST2/"
N_ENVS = 8

# === MPC CONFIGURATION ===
# use_mpc: Enable MPC layer at all? (False = pure RL, True = MPC enabled)
# mpc_mode: Which MPC mode?
#   - "shield": MPC only blocks collisions (reactive safety)
#   - "hierarchical": RL provides strategy, MPC executes smoothly (planning + safety)
USE_MPC = False  # Master flag: Enable MPC at all?
MPC_MODE = "hierarchical"  # "shield" OR "hierarchical" (only used if USE_MPC=True)

PHASES = [
    {"name": "Phase1_Basic", "occupancy": 0.0, "force_blocker": False, "steps": 3_000_000, "section": None, "penalty": -200.0},
    {"name": "Phase2_25pct", "occupancy": 0.25, "force_blocker": False, "steps": 3_000_000, "section": None, "penalty": -200.0},
    {"name": "Phase3_50pct", "occupancy": 0.5, "force_blocker": False, "steps": 3_000_000, "section": None, "penalty": -200.0},
    {"name": "Phase4_90pct", "occupancy": 0.9, "force_blocker": False, "steps": 3_000_000, "section": None, "penalty": -200.0},
]

class CurriculumEnv(ParkingPPOEnv):
    """Environment wrapper for curriculum learning with occupancy control"""
    
    occupancy_ratio = 0.0
    force_section = None  # None = random section, "Upper"/"Left"/"Middle"/"Right" = fixed
    
    def reset(self, seed=None, options=None):
        # Parent reset() already uses self.occupancy_ratio correctly
        # No need to override obstacle generation
        return super().reset(seed=seed, options=options)


def make_curriculum_env(rank, occupancy, penalty, log_dir, section=None, force_blocker=False, use_mpc=False, mpc_mode="shield"):
    """Create environment with curriculum settings"""
    def _init():
        env = CurriculumEnv(render_mode=None, log_dir=log_dir)
        env.occupancy_ratio = occupancy
        env.collision_penalty = penalty  # Set curriculum-specific penalty
        env.force_section = section
        env.force_blocker = force_blocker  # Enable path blocker if needed
        env.use_mpc = use_mpc  # Master flag: Enable MPC layer?
        env.mpc_mode = mpc_mode  # Which mode: "shield" or "hierarchical"
        env = RecordEpisodeStatistics(env)
        return env
    return _init

def train_phase(phase_config, model=None, resume=False, use_mpc=False, mpc_mode="shield"):
    """Train a single curriculum phase"""
    
    phase_name = phase_config["name"]
    occupancy = phase_config["occupancy"]
    penalty = phase_config["penalty"]
    steps = phase_config["steps"]
    section = phase_config.get("section")
    force_blocker = phase_config.get("force_blocker", False)  # Get force_blocker flag
    
    print(f"🎓 {phase_name}: {occupancy*100:.0f}% Occupancy, {steps/1e6:.1f}M steps, penalty={penalty}, blocker={force_blocker}")
    if use_mpc:
        if mpc_mode == "hierarchical":
            print("   🎯 MODE: RL strategy + MPC execution (hierarchical)")
        else:
            print("   🛡️  MODE: MPC safety shield (reactive only)")
    else:
        print("   ✅ MODE: Pure RL (no MPC)")
    
    os.makedirs(LOG_DIR, exist_ok=True)
    phase_dir = os.path.join(LOG_DIR, phase_name)
    os.makedirs(phase_dir, exist_ok=True)
    
    # Create vectorized environments with MPC configuration
    train_env = SubprocVecEnv([
        make_curriculum_env(i, occupancy, penalty, phase_dir, section, force_blocker, use_mpc, mpc_mode) for i in range(N_ENVS)
    ])
    eval_env = DummyVecEnv([
        make_curriculum_env(0, occupancy, penalty, phase_dir, section, force_blocker, use_mpc, mpc_mode)
    ])
    
    # Configure logger
    logger = configure(phase_dir, ["stdout", "tensorboard"])
    
    if model is None:
        # Create new model
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            tensorboard_log=phase_dir,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99, # 0.99 to 0.995 short to long  term progress
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,  # Encourage exploration (prevent policy collapse)
        )
    else:
        # Continue training with same model
        model.set_env(train_env)
    
    model.set_logger(logger)
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=phase_dir,
        log_path=phase_dir,
        eval_freq=50000,  # Less frequent eval (was 10000)
        deterministic=True,
        render=False
    )
    
    # Train
    model.learn(
        total_timesteps=steps,
        callback=eval_callback,
        progress_bar=True,
        reset_num_timesteps=False if resume else True
    )
    
    # Save phase model
    phase_model_path = os.path.join(phase_dir, "model")
    model.save(phase_model_path)
    print(f"✅ Phase model saved: {phase_model_path}")
    
    train_env.close()
    eval_env.close()
    
    return model

def test_all_sections(model_path, occupancy=0.0, episodes=10):
    """Test model on all 4 sections with all orientations"""
    
    model = PPO.load(model_path)
    
    sections_data = {
        "Upper": [],
        "Left": [],
        "Middle": [],
        "Right": []
    }
    
    print(f"🧪 Testing all sections ({episodes} episodes each)")
    
    for section in ["Upper", "Left", "Middle", "Right"]:
        successes = 0
        total_reward = 0
        
        for ep in range(episodes):
            env = CurriculumEnv(render_mode=None)
            env.occupancy_ratio = occupancy
            env.force_section = section
            env.force_blocker = False  # Don't force blocker during testing
            
            obs, info = env.reset()
            done = False
            ep_reward = 0
            steps = 0
            
            while not done and steps < 1000:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                ep_reward += reward
                steps += 1
            
            if info['is_success']:
                successes += 1
            
            total_reward += ep_reward
            sections_data[section].append({
                "success": info['is_success'],
                "reward": ep_reward,
                "steps": steps,
                "proximity": info['proximity_cost']
            })
            
            env.close()
        
        success_rate = (successes / episodes) * 100
        avg_reward = total_reward / episodes
        
        print(f"{section:10s}: Success {successes}/{episodes} ({success_rate:5.1f}%) | "
              f"Avg Reward: {avg_reward:7.2f}")
    
    return sections_data

def main():
    print("\n" + "="*70)
    print("🚀 PARKING AGENT CURRICULUM LEARNING")
    print("="*70)
    print(f"USE_MPC:  {USE_MPC}")
    print(f"MPC_MODE: {MPC_MODE}")
    print("-"*70)
    
    if not USE_MPC:
        print("✅ PURE RL TRAINING - No MPC interference")
    elif MPC_MODE == "hierarchical":
        print("🎯 HIERARCHICAL MODE: RL strategy layer + MPC execution layer")
        print("   (RL provides waypoints, MPC tracks smoothly while avoiding obstacles)")
    else:  # "shield"
        print("🛡️  SAFETY SHIELD MODE: MPC only blocks bad actions")
        print("   (Limited - big obstacles may cause idle behavior)")
    
    print("="*70 + "\n")
    
    model = None
    
    # Train through all phases
    for i, phase in enumerate(PHASES):
        model = train_phase(phase, model=model, resume=(i > 0), use_mpc=USE_MPC, mpc_mode=MPC_MODE)
    
    # Test final model on all sections
    final_model_path = os.path.join(LOG_DIR, PHASES[-1]["name"], "model")
    test_all_sections(final_model_path, occupancy=0.6, episodes=10)
    
    print("\n✅ Curriculum training complete!")
    print(f"Final model: {final_model_path}")


if __name__ == "__main__":
    main()

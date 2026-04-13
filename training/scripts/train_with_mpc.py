#!/usr/bin/env python3
"""
Standalone curriculum training script (no dependency on train_curriculum.py).

- Uses ParkingPPOEnv
- MPC Safety Shield is ALWAYS instantiated in the env
- Shield is turned ON/OFF per phase via env.shield_enabled

Phase 1: no obstacles, shield OFF (pure RL)
Phase 2-4: obstacles, shield ON
"""

import os
import sys
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import EvalCallback
from gymnasium.wrappers import RecordEpisodeStatistics

from src.env import ParkingPPOEnv

# CONFIG

LOG_DIR = "ppo_curriculum_logs_MPC_Shield_90%/"
N_ENVS = 8

PHASES = [
   # {"name": "Phase1_Basic", "occupancy": 0.0,  "steps": 2_500_000, "penalty": -200.0},
   # {"name": "Phase2_25pct", "occupancy": 0.25, "steps": 2_500_000, "penalty": -200.0},
   # {"name": "Phase3_50pct", "occupancy": 0.50, "steps": 2_500_000, "penalty": -200.0},
    {"name": "Phase4_90pct", "occupancy": 0.90, "steps": 10_000_000, "penalty": -200.0},
]

# Optional: skip phase 1 and load a pretrained model
SKIP_PHASE_1 = False
PHASE_1_MODEL_PATH = "ppo_curriculum_logs_MPC14/Phase1_Basic/best_model"

# ENV FACTORY

def make_env(rank: int, phase_dir: str, occupancy: float, penalty: float, shield_enabled: bool):
    def _init():
        env = ParkingPPOEnv(render_mode=None, log_dir=phase_dir)

        # Curriculum knobs
        env.occupancy_ratio = occupancy
        env.collision_penalty = penalty

        # Runtime shield gating (controllers still exist in env)
        env.shield_enabled = shield_enabled

        env = RecordEpisodeStatistics(env)
        return env

    return _init


# ======================
# TRAIN ONE PHASE
# ======================
def train_phase(phase_cfg, model=None, resume=False):
    phase_name = phase_cfg["name"]
    occupancy = phase_cfg["occupancy"]
    steps = phase_cfg["steps"]
    penalty = phase_cfg["penalty"]

    # Shield ON only if obstacles exist
    shield_enabled = (occupancy > 0.0)

    print("\n" + "=" * 80)
    print(f"🎓 {phase_name}")
    print(f"   occupancy={occupancy*100:.0f}% | steps={steps:,} | penalty={penalty}")
    print(f"   shield_enabled={'ON' if shield_enabled else 'OFF (pure RL)'}")
    print("=" * 80)

    os.makedirs(LOG_DIR, exist_ok=True)
    phase_dir = os.path.join(LOG_DIR, phase_name)
    os.makedirs(phase_dir, exist_ok=True)

    train_env = SubprocVecEnv([
        make_env(i, phase_dir, occupancy, penalty, shield_enabled) for i in range(N_ENVS)
    ])
    eval_env = DummyVecEnv([
        make_env(0, phase_dir, occupancy, penalty, shield_enabled)
    ])

    logger = configure(phase_dir, ["stdout", "tensorboard"])

    if model is None:
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            tensorboard_log=phase_dir,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
        )
    else:
        model.set_env(train_env)

    model.set_logger(logger)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=phase_dir,
        log_path=phase_dir,
        eval_freq=50_000,
        deterministic=True,
        render=False
    )

    model.learn(
        total_timesteps=steps,
        callback=eval_callback,
        progress_bar=True,
        reset_num_timesteps=False if resume else True
    )

    save_path = os.path.join(phase_dir, "model")
    model.save(save_path)
    print(f"✅ Saved model: {save_path}")

    train_env.close()
    eval_env.close()
    return model



# MAIN

if __name__ == "__main__":
    print("\n🚀 Standalone Curriculum Training (RL + Shield MPC gated per phase)\n")

    model = None

    if SKIP_PHASE_1:
        print(f"⏭️  SKIP Phase 1 -> Loading: {PHASE_1_MODEL_PATH}")
        model = PPO.load(PHASE_1_MODEL_PATH)
        start_idx = 1
    else:
        start_idx = 0

    for i in range(start_idx, len(PHASES)):
        resume = (model is not None)  # resume after first trained/loaded phase
        model = train_phase(PHASES[i], model=model, resume=resume)

    print("\n✅ Curriculum training completed!")

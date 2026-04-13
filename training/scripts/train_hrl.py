#!/usr/bin/env python3
"""
HRL (Hierarchical RL) Training Script
Architecture: RL (strategy planner) + MPC (low-level executor)

📊 VISUALIZE: tensorboard --logdir=ppo_hrl_logs/
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.logger import configure
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback, CallbackList
from gymnasium.wrappers import RecordEpisodeStatistics

from src.env import ParkingPPOEnv

# Configurable parameters
LOG_DIR = "ppo_hrl_logs/"
N_ENVS = 8
DEVICE = "auto"

# FIX 6: Set to True if SubprocVecEnv crashes at startup (CasADi conflict)
USE_DUMMY_VEC = False

PHASES = [
    {
        "name": "Phase1_Basic",
        "occupancy": 0.0,
        "steps": 5_000_000,      
        "penalty": -500.0,
    },
    {
        "name": "Phase2_25pct",
        "occupancy": 0.25,
        "steps": 3_000_000,
        "penalty": -500.0,
    },
    {
        "name": "Phase3_50pct",
        "occupancy": 0.50,
        "steps": 3_000_000,
        "penalty": -500.0,
    },
    {
        "name": "Phase4_75pct",
        "occupancy": 0.75,
        "steps": 3_000_000,
        "penalty": -500.0,
    },
    {
        "name": "Phase5_90pct",
        "occupancy": 0.90,
        "steps": 3_000_000,
        "penalty": -500.0,
    },
]

# Env factory
def make_hrl_env(rank: int, phase_dir: str, occupancy: float, penalty: float):
    def _init():
        env = ParkingPPOEnv(render_mode=None, log_dir=phase_dir)
        env.use_mpc = True
        env.mpc_mode = "hierarchical"
        env.occupancy_ratio = occupancy
        env.collision_penalty = penalty
        env = RecordEpisodeStatistics(env)
        return env
    return _init


def make_vec_env(n_envs, phase_dir, occupancy, penalty):
    """
    FIX 6: Try SubprocVecEnv first, fall back to DummyVecEnv if CasADi
    has issues with multiprocessing (common on Windows or with IPOPT).
    """
    env_fns = [make_hrl_env(i, phase_dir, occupancy, penalty) for i in range(n_envs)]

    if USE_DUMMY_VEC:
        print("   Using DummyVecEnv (single process)")
        return DummyVecEnv(env_fns)

    try:
        vec_env = SubprocVecEnv(env_fns)
        # Test that it actually works (CasADi can fail silently)
        vec_env.reset()
        print(f"   Using SubprocVecEnv ({n_envs} parallel envs)")
        return vec_env
    except Exception as e:
        print(f"   ⚠️  SubprocVecEnv failed ({e}), falling back to DummyVecEnv")
        return DummyVecEnv(env_fns)


# Train phase function
def train_phase(phase_cfg, model=None):
    phase_name   = phase_cfg["name"]
    occupancy    = phase_cfg["occupancy"]
    steps        = phase_cfg["steps"]
    penalty      = phase_cfg["penalty"]

    print("\n" + "=" * 80)
    print(f"🎯 HRL {phase_name}")
    print(f"   Occupancy:         {occupancy*100:.0f}%")
    print(f"   Steps:             {steps:,}")
    print(f"   Collision penalty: {penalty}")
    print("   PPO hyperparams:   Stable-Baselines3 defaults")
    print("=" * 80)

    os.makedirs(LOG_DIR, exist_ok=True)
    phase_dir = os.path.join(LOG_DIR, phase_name)
    os.makedirs(phase_dir, exist_ok=True)

    train_env = make_vec_env(N_ENVS,  phase_dir, occupancy, penalty)
    eval_env  = make_vec_env(1,       phase_dir, occupancy, penalty)

    logger = configure(phase_dir, ["stdout", "tensorboard"])

    if model is None:
        print("   Creating new PPO policy...")
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            tensorboard_log=LOG_DIR,
            device=DEVICE,
        )
    else:
        print("   Transferring policy to next phase...")
        model.set_env(train_env)

    model.set_logger(logger)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=phase_dir,
        log_path=phase_dir,
        eval_freq=20_000,
        n_eval_episodes=10,        # More evals for reliable success rate estimate
        deterministic=True,
        render=False,
    )

    success_callback = SuccessRateCallback(check_freq=200)

    print(f"   Starting training ({steps:,} steps)...")
    print(f"   📊 View: tensorboard --logdir={LOG_DIR}  → http://localhost:6006")

    model.learn(
        total_timesteps=steps,
        callback=CallbackList([eval_callback, success_callback]),
        log_interval=100,
        progress_bar=True,
        reset_num_timesteps=False,  # Keep global step count across phases
    )

    final_path = os.path.join(phase_dir, "final_model")
    model.save(final_path)
    print(f"   ✅ Phase complete → {final_path}")

    train_env.close()
    eval_env.close()

    return model


# =================== SUCCESS RATE CALLBACK ===================
class SuccessRateCallback(BaseCallback):
    """Log parking success rate to TensorBoard."""
    def __init__(self, check_freq=200, verbose=0):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.successes = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.successes.append(float(info.get("is_success", 0)))
                if len(self.successes) >= self.check_freq:
                    rate = sum(self.successes[-self.check_freq:]) / self.check_freq
                    self.logger.record("custom/success_rate", rate)
        return True


# =================== MAIN ===================
def main():
    print("\n" + "=" * 80)
    print("🚀 HRL CURRICULUM TRAINING")
    print("   RL selects ROI (0-8) → MPC executes control safely")
    print("=" * 80)
    print(f"\n📊 Run in parallel terminal:")
    print(f"   tensorboard --logdir={LOG_DIR}")
    print(f"   http://localhost:6006\n")

    # Change to resume from a specific phase (0-indexed)
    skip_to_phase = 0

    # To resume from a saved model, load it here:
    # from stable_baselines3 import PPO
    # model = PPO.load("ppo_hrl_logs/Phase2_25pct/final_model")

    model = None

    for phase_idx, phase_cfg in enumerate(PHASES[skip_to_phase:], start=skip_to_phase):
        try:
            model = train_phase(phase_cfg, model=model)
            print(f"\n✅ {phase_cfg['name']} complete!")

        except KeyboardInterrupt:
            print(f"\n⏸️  Paused at {phase_cfg['name']} (phase {phase_idx})")
            print(f"   To resume: set skip_to_phase={phase_idx} and reload model")
            if model:
                pause_path = os.path.join(LOG_DIR, f"paused_phase{phase_idx}")
                model.save(pause_path)
                print(f"   Model saved to {pause_path}")
            return

        except Exception as e:
            print(f"\n❌ Error in {phase_cfg['name']}: {e}")
            import traceback
            traceback.print_exc()
            return

    print("\n" + "=" * 80)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()

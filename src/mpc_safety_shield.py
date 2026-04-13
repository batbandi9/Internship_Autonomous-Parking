#!/usr/bin/env python3
"""
Safety Shield MPC Controller using CasADi
Minimizes collision risk and emergency braking cost
Designed as a secondary safety layer independent of RL policy

Vehicle Model: Kinematic Bicycle Model
State: [x, y, theta, v]
Control: [steering, acceleration]
"""

import numpy as np
import casadi as ca
from typing import Tuple, Optional


class MPCSafetyShield:
    """
    Safety-Focused MPC Controller.
    Primary objective: Minimize collision risk and unsafe speeds.
    Secondary objective: Smooth control inputs.
    
    KEY DIFFERENCES from MPCController:
    - HARD constraints on obstacle avoidance (not soft)
    - Prioritizes braking safety over trajectory tracking
    - Shorter horizon (N=10) for fast reactivity
    - High penalty on acceleration (prefer gentle braking)
    - No reference trajectory dependency (pure safety focus)
    """
    
    def __init__(
        self,
        dt: float = 0.1,
        horizon: int = 30,        # 3.0s for safety reactivity
        car_length: float = 4.0,  # meters
        max_speed: float = 4.0,   # m/s
        max_accel: float = 2.0,   # m/s^2
        max_steering: float = 0.785,  # ~45 degrees
        max_obstacles: int = 2,
        safety_margin: float = 0.30,
    ):
        self.dt = dt
        self.horizon = horizon
        self.L = car_length
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.max_steering = max_steering
        self.max_obstacles = max_obstacles
        self.safety_margin = safety_margin
        # Car radius = half-width + margin (1.1m for 2m wide car with 0.1m clearance)
        self.car_radius = 2.0  # Circumscribing circle radius for 4.0m × 2.0m car
        
        self.obstacles = []
        self.last_solve_failed = False
        self.last_slack = None
        
        # SAFETY-FOCUSED COSTS
        # Only objective: Track RL actions while staying safe
        self.R_rl_0 = np.diag([0.5, 0.5])  # MINIMAL: Safety is absolute priority
        self.R_control_effort = np.diag([0.1, 0.1])  # Control effort regularization for future steps

        self.lambda_smooth = 0.1  # Smoothness penalty for steering rate of change
        
        self.X_sol = None
        self.U_sol = None
        
        # Build the safety-focused optimizer
        self._build_solver()
    
    def _build_solver(self):
        """Build CasADi NLP solver optimized for safety."""
        N = self.horizon
        
        # Symbolic variables
        x = ca.SX.sym('x')
        y = ca.SX.sym('y')
        theta = ca.SX.sym('theta')
        v = ca.SX.sym('v')
        state = ca.vertcat(x, y, theta, v)
        n_state = 4
        
        # Control: [steering, acceleration]
        delta = ca.SX.sym('delta')
        a = ca.SX.sym('a')
        control = ca.vertcat(delta, a)
        n_control = 2
        
        # Kinematic bicycle model
        x_dot = v * ca.cos(theta)
        y_dot = v * ca.sin(theta)
        theta_dot = (v / self.L) * ca.tan(delta)
        v_dot = a
        
        state_dot = ca.vertcat(x_dot, y_dot, theta_dot, v_dot)
        
        # Discretize with Forward Euler
        f = ca.Function('f', [state, control], [state + self.dt * state_dot])
        
        # Optimization Variables
        X = ca.SX.sym('X', n_state, N + 1)
        U = ca.SX.sym('U', n_control, N)
        
        # Parameters: [Initial State | Desired RL Actions (2) | Obstacles]
        n_obs_params = 3 * self.max_obstacles
        P = ca.SX.sym('P', n_state + 2 + n_obs_params)
        
        # Slack variables for collision avoidance (soft constraints with HUGE penalty)
        s = ca.SX.sym('s', self.max_obstacles * N)
        
        # Cost Function - SAFETY FOCUSED + RL TRACKING
        cost = 0
        g = []
        
        # Extract desired RL actions from parameters
        desired_steering = P[n_state]
        desired_accel = P[n_state + 1]
        cost = 0
        g = []
        
        # Initial state constraint
        g.append(X[:, 0] - P[:n_state])
        
        for k in range(N):
            # RL TRACKING COST: Penalize deviation from desired RL actions (FIRST STEP ONLY)
            # RL only provides 1-step ahead, so only track at k=0
            if k == 0:
                rl_error = ca.vertcat(U[0, k] - desired_steering, U[1, k] - desired_accel)
                cost += ca.mtimes([rl_error.T, self.R_rl_0, rl_error])
            else:
                # Future steps: control effort regularization (minimize action magnitudes)
                control = ca.vertcat(U[0, k], U[1, k])
                cost += ca.mtimes([control.T, self.R_control_effort, control])
            
            # SOFT collision constraint penalty (REQUIRED for collision avoidance)
            obs_slack_penalty = 1e8  # HUGE penalty - safety is ABSOLUTE priority
            cost += obs_slack_penalty * ca.sum1(s[k * self.max_obstacles:(k + 1) * self.max_obstacles]**2)
            
            # Dynamics constraint
            x_next = f(X[:, k], U[:, k])
            g.append(X[:, k + 1] - x_next)
        
        # HARD OBSTACLE CONSTRAINTS with SOFT slack
        # Extract obstacle parameters
        obs_params = P[n_state + 2:]
        
        for i in range(self.max_obstacles):
            obs_x = obs_params[i * 3]
            obs_y = obs_params[i * 3 + 1]
            obs_r = obs_params[i * 3 + 2]
            
            for k in range(N):
                slack_idx = k * self.max_obstacles + i
                
                # Ego position at step k (use center point)
                ego_x = X[0, k]
                ego_y = X[1, k]
                
                # Single point-based constraint with conservative radius
                dist_sq = (ego_x - obs_x)**2 + (ego_y - obs_y)**2
                safe_dist_sq = (self.car_radius + obs_r)**2
                g.append(dist_sq + s[slack_idx] - safe_dist_sq)
                
        
        # Decision Variables
        OPT_variables = ca.vertcat(
            ca.reshape(X, -1, 1),
            ca.reshape(U, -1, 1),
            s
        )
        
        # Constraints
        g = ca.vertcat(*g)
        
        # Bounds
        n_dynamics_constraints = n_state * (N + 1)
        n_obstacle_constraints = N * self.max_obstacles  # Single constraint per obstacle
        
        # Variable bounds
        self.lbx = []
        self.ubx = []
        
        # State bounds: x, y unbounded; theta unbounded; v >= -max_speed/2 (backward)
        for _ in range(N + 1):
            self.lbx += [-ca.inf, -ca.inf, -ca.inf, -self.max_speed / 2]
            self.ubx += [ca.inf, ca.inf, ca.inf, self.max_speed]
        
        # Control bounds
        for _ in range(N):
            self.lbx += [-self.max_steering, -self.max_accel]
            self.ubx += [self.max_steering, self.max_accel]
        
        # Slack bounds (s >= 0)
        self.lbx += [0.0] * (self.max_obstacles * N)
        self.ubx += [ca.inf] * (self.max_obstacles * N)
        
        # Constraint bounds
        self.lbg = [0] * n_dynamics_constraints
        self.ubg = [0] * n_dynamics_constraints
        
        # Obstacle constraints: g >= 0
        self.lbg += [0] * n_obstacle_constraints
        self.ubg += [ca.inf] * n_obstacle_constraints
        
        # NLP Solver
        nlp = {'x': OPT_variables, 'f': cost, 'g': g, 'p': P}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 100,  # Increased for better convergence
            'ipopt.warm_start_init_point': 'yes',
            'print_time': 0
        }
        self.solver = ca.nlpsol('safety_shield_solver', 'ipopt', nlp, opts)
        self.n_state = n_state
        self.n_control = n_control
    
    def compute_control(
        self,
        current_state: np.ndarray,
        desired_steering: float = 0.0,
        desired_accel: float = 0.0
    ) -> Tuple[float, float]:
        """
        Compute safety-optimal control that tracks RL actions when safe.
        
        Args:
            current_state: [x, y, theta, v]
            desired_steering: RL desired steering (physical units)
            desired_accel: RL desired acceleration (physical units)
        
        Returns:
            (steering, acceleration)
        """
        N = self.horizon
        
        # Parameter packing: [current_state | desired_steering | desired_accel | obstacles]
        # Initialize inactive obstacles: far position (1e6, 1e6) with radius 0
        obs_params = np.zeros(3 * self.max_obstacles)
        for i in range(self.max_obstacles):
            obs_params[i * 3] = 1e6          # Far x
            obs_params[i * 3 + 1] = 1e6      # Far y
            obs_params[i * 3 + 2] = 0.0      # Zero radius (inactive)
        
        # Fill in actual obstacles
        for i, (obs_x, obs_y, obs_r) in enumerate(self.obstacles[:self.max_obstacles]):
            obs_params[i * 3] = obs_x
            obs_params[i * 3 + 1] = obs_y
            obs_params[i * 3 + 2] = obs_r
        
        p = np.concatenate([
            current_state,
            [desired_steering, desired_accel],
            obs_params
        ])  # Point-based collision model (uses car_radius for safety margin)
        
        # Warm Start
        if self.X_sol is None:
            x0_states = np.tile(current_state, (N + 1, 1)).flatten()
            x0_controls = np.zeros(self.n_control * N)
        else:
            states_2d = self.X_sol.reshape((N + 1, self.n_state))
            states_2d = np.vstack([states_2d[1:], states_2d[-1:]])
            x0_states = states_2d.flatten()
            
            controls_2d = self.U_sol.reshape((N, self.n_control))
            controls_2d = np.vstack([controls_2d[1:], controls_2d[-1:]])
            x0_controls = controls_2d.flatten()
        
        x0 = np.concatenate([x0_states, x0_controls, np.zeros(self.max_obstacles * N)])
        
        # Solve
        self.last_solve_failed = False
        self.last_slack = None
        self.last_cost = 0.0
        
        try:
            sol = self.solver(
                x0=x0, lbx=self.lbx, ubx=self.ubx, lbg=self.lbg, ubg=self.ubg, p=p
            )
            
            opt_var = sol['x'].full().flatten()
            n_states_total = self.n_state * (N + 1)
            n_controls_total = self.n_control * N
            
            self.X_sol = opt_var[:n_states_total]
            self.U_sol = opt_var[n_states_total:n_states_total + n_controls_total]
            self.slack_sol = opt_var[n_states_total + n_controls_total:]
            self.last_slack = self.slack_sol
            
            # Extract cost value
            self.last_cost = float(sol['f'])
            
            # Check if MPC is detecting collision risk (non-zero slack)
            max_slack = np.max(np.abs(self.slack_sol)) if len(self.slack_sol) > 0 else 0.0
            if max_slack > 0.01:
                # print(f"  ⚠️  MPC DETECTED COLLISION RISK: max_slack={max_slack:.4f} (cost={self.last_cost:.2f})")
                pass
            # Print trajectory waypoints - every 5th step (~10-20% of horizon)
            N = self.horizon
            X_traj = self.X_sol.reshape((N + 1, self.n_state))
            # print(f"[MPC Shield] Cost: {self.last_cost:.2f} | N={N}", end="")
            for i in range(0, N + 1, 20):  # Every 5th step
                x, y, theta, v = X_traj[i]
                # print(f" | S{i}: ({x:.0f},{y:.0f}) v={v:.2f}", end="")
            # print()
            
            steering = float(self.U_sol[0])
            acceleration = float(self.U_sol[1])
            
        except Exception as e:
            # SAFETY FALLBACK: Emergency stop
            self.last_solve_failed = True
            steering = 0.0
            acceleration = -self.max_accel  # Maximum braking
            self.last_cost = float('inf')
        
        return steering, acceleration
    
    def reset(self):
        """Reset warm-start solutions."""
        self.X_sol = None
        self.U_sol = None
    
    def set_obstacles(self, obstacles: list):
        """Update obstacle list. Format: [(x, y, radius), ...]"""
        self.obstacles = obstacles[:self.max_obstacles]


def test_safety_shield():
    """Test safety shield independently."""
    print("Testing Safety Shield MPC...")
    shield = MPCSafetyShield(dt=0.1, horizon=30, car_length=4.0)
    
    # Test scenario: vehicle approaching obstacle
    current_state = np.array([0.0, 0.0, 0.0, 3.0])  # Moving forward at 3 m/s
    
    # Obstacle ahead
    shield.set_obstacles([(5.0, 0.0, 1.0)])
    
    state = current_state.copy()
    total_cost = 0.0
    
    # Test with RL desired actions (e.g., full forward)
    desired_steering = 0.0
    desired_accel = 2.0
    
    for step in range(100):
        steering, accel = shield.compute_control(state, desired_steering, desired_accel)
        cost = shield.last_cost
        total_cost += cost
        
        # RL tracking cost only
        rl_error = (steering - desired_steering)**2 + (accel - desired_accel)**2
        rl_cost = rl_error  # R_rl_track is identity, so cost = error
        
        print(f"Step {step}: pos={state[:2].round(2)}, v={state[3]:.2f}, "
             f"steering={steering:.3f}, accel={accel:.3f} | "
             f"cost={cost:.4f}, rl_error={rl_error:.4f}")
        
        # Simulate vehicle
        state[0] += state[3] * shield.dt * np.cos(state[2])
        state[1] += state[3] * shield.dt * np.sin(state[2])
        state[2] += (state[3] / shield.L) * np.tan(steering) * shield.dt
        state[3] += accel * shield.dt
        state[3] = np.clip(state[3], -shield.max_speed/2, shield.max_speed)
        
        # Check if stopped
        if abs(state[3]) < 0.05:
            print(f"\nVehicle stopped safely at step {step}")
            print(f"Total cost: {total_cost:.4f}, Avg step cost: {total_cost/(step+1):.4f}")
            break


if __name__ == "__main__":
    test_safety_shield()

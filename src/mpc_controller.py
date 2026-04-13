#!/usr/bin/env python3
"""
Low-Level MPC Controller using CasADi
For Hierarchical RL: RL provides waypoints, MPC tracks them

Vehicle Model: Kinematic Bicycle Model
State: [x, y, theta, v]
Control: [steering, acceleration]
"""

import numpy as np
import casadi as ca
from typing import Tuple, Optional


class MPCController:
    """
    Model Predictive Controller for vehicle trajectory tracking.
    Uses CasADi for efficient optimization.
    
    ARCHITECTURE NOTE (Critical Design):
    - Obstacles are PARAMETERIZED (passed as runtime parameters P) not baked into the solver graph
    - This allows dynamic obstacle updates without rebuilding the solver (very slow operation)
    - max_obstacles pre-allocates constraint capacity; inactive obstacles at (-10000, -10000)
    
    SAFETY FILTER MODE:
    - Soft Constraints with MASSIVE penalty (1e6) ensure solver feasibility but forbid collisions.
    - Horizon N=10 ensures braking distance is visible.
    """
    
    def __init__(
        self,
        dt: float = 0.1,
        horizon: int = 10,        # UPDATED: 3.0s horizon to see braking distance
        car_length: float = 4.0,  # meters
        max_speed: float = 4.0,   # m/s
        max_accel: float = 2.0,   # m/s^2
        max_steering: float = 0.785,  # ~45 degrees
        obstacle_avoidance: bool = True,  # Enable obstacle constraints
        max_obstacles: int = 20,  # Maximum obstacles (for CasADi graph)
    ):
        self.dt = dt
        self.horizon = horizon
        self.L = car_length  # Wheelbase
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.max_steering = max_steering
        self.obstacle_avoidance = obstacle_avoidance
        self.max_obstacles = max_obstacles
        
        # Obstacle list: (x, y, radius) in meters
        self.obstacles = []
        self.car_radius = 2.2  # Tighter radius for parking
        self.last_solve_failed = False
        self.last_slack = None
        
        # 1. TRACKING (Intent): Low weights allow deviation if needed
        # [x, y, theta, v]
        self.Q = np.diag([2.0, 2.0, 1.0, 2.0]) 

        # 2. CONTROL (Smoothness): Very low to allow aggressive dodges
        # [steering, acceleration]
        self.R = np.diag([0.1, 0.01])              

        # 3. SAFETY (The Guardian): 1 Million penalty
        # Technically "Soft" (to prevent crashes) but practically "Hard"
        self.slack_penalty = 1_000_000  # CRITICAL: Obstacle violations now cost 1M instead of 1K 
        
        self.Q_terminal = self.Q * 10              # Terminal cost
        
        # Build the optimization problem
        self._build_solver()
    
    def _build_solver(self):
        """Build the CasADi NLP solver for MPC."""
        N = self.horizon
        
        # Symbolic variables
        # State: [x, y, theta, v]
        x = ca.SX.sym('x')
        y = ca.SX.sym('y')
        theta = ca.SX.sym('theta')
        v = ca.SX.sym('v')
        state = ca.vertcat(x, y, theta, v)
        n_state = 4
        
        # Control: [steering, acceleration]
        delta = ca.SX.sym('delta')  # steering angle
        a = ca.SX.sym('a')          # acceleration
        control = ca.vertcat(delta, a)
        n_control = 2
        
        # Kinematic bicycle model dynamics
        x_dot = v * ca.cos(theta)
        y_dot = v * ca.sin(theta)
        theta_dot = (v / self.L) * ca.tan(delta)
        v_dot = a
        
        state_dot = ca.vertcat(x_dot, y_dot, theta_dot, v_dot)
        
        # Discretize with Forward Euler
        f = ca.Function('f', [state, control], [state + self.dt * state_dot])
        
        # Optimization Variables
        X = ca.SX.sym('X', n_state, N + 1)   # States from 0 to N
        U = ca.SX.sym('U', n_control, N)      # Controls from 0 to N-1
        
        # Parameters: [Initial State | Single Reference Target | Obstacles]
        n_obs_params = 3 * self.max_obstacles
        P = ca.SX.sym('P', n_state + n_state + n_obs_params)
        
        # Cost Function
        cost = 0
        g = []  # Constraints
        
        # Initial state constraint (ensures X_0 to match current state)
        g.append(X[:, 0] - P[:n_state])

        # Single target reference used for all stages and terminal cost.
        ref_target = P[n_state : n_state + n_state]
        
        for k in range(N):
            ref_k = ref_target
            # State error
            state_error = X[:, k] - ref_k
            
            # Wrap angle error to [-pi, pi]
            theta_error = X[2, k] - ref_k[2]
            theta_error_wrapped = ca.atan2(ca.sin(theta_error), ca.cos(theta_error))
            state_error[2] = theta_error_wrapped
            
            # Stage cost
            cost += ca.mtimes([state_error.T, self.Q, state_error])
            cost += ca.mtimes([U[:, k].T, self.R, U[:, k]])
            
            # Dynamics constraint
            x_next = f(X[:, k], U[:, k])
            g.append(X[:, k + 1] - x_next)
        
        # Slack Variables (Soft Constraints)
        s = None
        if self.obstacle_avoidance:
            s = ca.SX.sym('s', self.max_obstacles * N)
            # Quadratic penalty with massive weight
            cost += self.slack_penalty * ca.sum1(s**2)
        
        # Obstacle Constraints
        if self.obstacle_avoidance:
            obs_params = P[-3 * self.max_obstacles:]
            
            for i in range(self.max_obstacles):
                obs_x = obs_params[i * 3]
                obs_y = obs_params[i * 3 + 1]
                obs_r = obs_params[i * 3 + 2]
                
                for k in range(N):
                    dist_sq = (X[0, k] - obs_x)**2 + (X[1, k] - obs_y)**2
                    safe_dist_sq = (self.car_radius + obs_r)**2
                    slack_idx = k * self.max_obstacles + i
                    
                    # Soft constraint: dist^2 + slack >= safe_dist^2
                    g.append(dist_sq + s[slack_idx] - safe_dist_sq)
        
        # Terminal cost
        ref_N = ref_target
        terminal_error = X[:, N] - ref_N
        theta_error_terminal = X[2, N] - ref_N[2]
        terminal_error[2] = ca.atan2(ca.sin(theta_error_terminal), ca.cos(theta_error_terminal))
        cost += ca.mtimes([terminal_error.T, self.Q_terminal, terminal_error])
    
        # Decision Variables flattens into one vector
        OPT_variables = ca.vertcat(
            ca.reshape(X, -1, 1),
            ca.reshape(U, -1, 1)
        )
        if self.obstacle_avoidance and s is not None:
            OPT_variables = ca.vertcat(OPT_variables, s)
        
        # Constraints into a single vector
        g = ca.vertcat(*g)
        
        # Bounds
        n_vars = n_state * (N + 1) + n_control * N
        if self.obstacle_avoidance:
            n_vars += self.max_obstacles * N
        
        n_dynamics_constraints = n_state * (N + 1)
        n_obstacle_constraints = 0
        if self.obstacle_avoidance:
            n_obstacle_constraints = N * self.max_obstacles
        
        # Variable bounds
        self.lbx = []
        self.ubx = []
        
        # State bounds
        for _ in range(N + 1):
            self.lbx += [-ca.inf, -ca.inf, -ca.inf, -self.max_speed / 2]
            self.ubx += [ca.inf, ca.inf, ca.inf, self.max_speed]
        
        # Control bounds
        for _ in range(N):
            self.lbx += [-self.max_steering, -self.max_accel]
            self.ubx += [self.max_steering, self.max_accel]
        
        # Slack bounds (s >= 0)
        if self.obstacle_avoidance:
            self.lbx += [0.0] * (self.max_obstacles * N)
            self.ubx += [ca.inf] * (self.max_obstacles * N)
        
        # Constraint bounds (g = 0 for dynamics, g >= 0 for obstacles)
        self.lbg = [0] * n_dynamics_constraints
        self.ubg = [0] * n_dynamics_constraints
        
        if self.obstacle_avoidance:
            self.lbg += [0] * n_obstacle_constraints
            self.ubg += [ca.inf] * n_obstacle_constraints
        
        # NLP Solver
        nlp = {'x': OPT_variables, 'f': cost, 'g': g, 'p': P}
        opts = {
            'ipopt.print_level': 0,
            'ipopt.max_iter': 100,
            'ipopt.warm_start_init_point': 'yes',
            'print_time': 0
        }
        self.solver = ca.nlpsol('mpc_solver', 'ipopt', nlp, opts)
        self.n_state = n_state
        self.n_control = n_control
        self.X_sol = None
        self.U_sol = None
    
    def compute_control(
        self,
        current_state: np.ndarray,
        reference_target: np.ndarray,
        ignore_target_heading_velocity: bool = False,
    ) -> Tuple[float, float]:
        """Compute optimal control with emergency brake failsafe."""
        N = self.horizon

        # Expect one target [x_ref, y_ref, theta_ref, v_ref].
        # If input is (1,4), this still resolves to the same single target.
        ref_target = np.asarray(reference_target).reshape(-1, self.n_state)[-1]
        if ignore_target_heading_velocity:
            ref_target = np.array(ref_target, copy=True)
            ref_target[2] = current_state[2]
            ref_target[3] = current_state[3]
        
        # Parameter Packing
        p_state_and_ref = np.concatenate([current_state, ref_target])
        
        obs_params = np.full(3 * self.max_obstacles, -10000.0)
        for i, (obs_x, obs_y, obs_r) in enumerate(self.obstacles[:self.max_obstacles]):
            obs_params[i * 3] = obs_x
            obs_params[i * 3 + 1] = obs_y
            obs_params[i * 3 + 2] = obs_r
        
        p = np.concatenate([p_state_and_ref, obs_params])
        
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
        
        x0 = np.concatenate([x0_states, x0_controls])
        if self.obstacle_avoidance:
            x0 = np.concatenate([x0, np.zeros(self.max_obstacles * N)])
        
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
            
            if self.obstacle_avoidance:
                self.slack_sol = opt_var[n_states_total + n_controls_total:]
                self.last_slack = self.slack_sol
            
            # Extract cost value
            self.last_cost = float(sol['f'])
            
            steering = float(self.U_sol[0])
            acceleration = float(self.U_sol[1])
            
        except Exception as e:
            # SAFETY FALLBACK
            self.last_solve_failed = True
            self.last_slack = None
            self.last_cost = float('inf')
            steering = 0.0
            # PANIC STOP: Maximum braking if solver fails
            acceleration = -self.max_accel
        
        return steering, acceleration
    
    def reset(self):
        self.X_sol = None
        self.U_sol = None
    
    def set_obstacles(self, obstacles: list):
        self.obstacles = obstacles[:self.max_obstacles]

if __name__ == "__main__":
    test_mpc_standalone()
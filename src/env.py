#!/usr/bin/env python3
import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Optional

# Handle both module and script imports
try:
    from .mpc_controller import MPCController
    from .mpc_safety_shield import MPCSafetyShield
except ImportError:
    from mpc_controller import MPCController
    from mpc_safety_shield import MPCSafetyShield

class ParkingPPOEnv(gym.Env):
    """
    Gymnasium environment for autonomous vehicle parking using PPO.
    Features:
    - Multi-Scenario Training (Perpendicular, Angled, Parallel)
    - LIDAR Perception (Raycasting)
    - Precise OBB Collision
    - Busy Parking Lot with Random Obstacles
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(self, render_mode: Optional[str] = None, log_dir: Optional[str] = None):
        super().__init__()
        
        # --- Config ---
        self.render_mode = render_mode
        self.log_dir = log_dir  # Directory for logging metrics
        self.screen_width = 1000
        self.screen_height = 800
        self.debug_radar = False  # Debug flag for radar
        
        # Vehicle Specs
        self.car_length = 40.0 
        self.car_width = 20.0
        self.max_speed = 4.0
        self.max_accel = 2.0
        self.max_steering = 0.785  # ~45 degrees
        self.pixels_per_meter = 10
        self.dt = 0.1 

        # LIDAR Config
        self.num_rays = 16  # Increased from 8 for better obstacle coverage
        self.lidar_range = 150.0

        # Obstacle & Car Radii for MPC
        self.car_radius = 1.0  # Car radius in meters (for safety constraint)
        self.obs_radius = 1.0  # Dynamic obstacle radius - set in step() based on distance

        # Simulation Config
        self.max_episode_steps = 1000
        self.step_count = 0
        self.reward_pygame = 0
        
        # Episode Metrics (for MPC monitoring)
        self.episode_mpc_overrides = 0
        self.episode_mpc_failures = 0
        self.episode_total_slack = 0
        self.episode_reward = 0
        self.episode_success = False
        
        # Curriculum Config
        self.occupancy_ratio = 0.9  # Default occupancy
        self.collision_penalty = -500.0  # Default penalty, can be overridden per phase
        # self.min_aisle_obstacles = 2  # Ensure obstacles on driving path

        # Reward Config
        self.success_cost_threshold = 4e-4  # FIX 1: 50px position + 10° angle tolerance (realistic, was 1e-3)
        self.reward_weights = np.array([0.4, 0.4, 0.2, 0], dtype=np.float32)
        self.reward_p_norm = 1
        
        self.parking_spots = []
        
        # MPC CONTROL MODES
        # use_mpc: Enable MPC layer (if False, pure RL with no MPC interference)
        # mpc_mode: How MPC should work
        #   - "shield": MPC blocks bad actions (reactive safety only)
        #   - "hierarchical": RL provides strategy, MPC executes smoothly (planning + safety)
        self.use_mpc = True  # Master flag: Enable MPC at all?
        self.mpc_mode = "hierarchical"  # Which mode: "shield" or "hierarchical"
        
        # Initialize MPC controllers
        # Use REAL CasADi MPC
        # Ensure mpc_controller.py is in the same folder or path
        try:
            from .mpc_controller import MPCController
            from .mpc_safety_shield import MPCSafetyShield
        except ImportError:
            from mpc_controller import MPCController
            from mpc_safety_shield import MPCSafetyShield
            
        self.mpc_safety = MPCController(
            dt=self.dt,
            horizon=5,               # 4 safety:  3.0s planning (with soft tracking, allows deviations)
            car_length=self.car_length / self.pixels_per_meter,
            max_speed=self.max_speed,
            max_accel=self.max_accel,
            max_steering=self.max_steering,
            obstacle_avoidance=True,
            max_obstacles=6,          # Only nearest 2 obstacles x3 circle representation
        )
        
        # Safety Shield (Emergency override layer)
        self.safety_shield = MPCSafetyShield(
            dt=self.dt,
            horizon=20,               # 4.0s for complex obstacle navigation
            car_length=self.car_length / self.pixels_per_meter,
            max_speed=self.max_speed,
            max_accel=self.max_accel,
            max_steering=self.max_steering,
            max_obstacles=6,          # 2 obstacles × 3 circles each = 6 total
            safety_margin=0.0  # Margin handled dynamically by r_obs in step()
        )
        
        # Reduce activation distance - only shield when VERY close
        self.mpc_activation_distance = 20.0  # In METERS (was 400 pixels = 40m, way too far!)
        self.mpc_obstacle_radius_m = 0.5     # INCREASED: larger radius for safer separation
        
        # Safety shield activation parameters
        self.episode_shield_activations = 0
        self.shield_enabled = True  # Toggle for safety shield
        self.obstacles = []

        # State variables
        self.car_x, self.car_y, self.car_angle, self.car_speed = 0.0, 0.0, 0.0, 0.0
        self.target_x, self.target_y, self.target_angle = 0.0, 0.0, 0.0
        self.initial_delta_x = self.screen_width
        self.initial_delta_y = self.screen_height
        
        # Grid system
        # Each cell = one car footprint (40px × 20px = 4m × 2m)
        self.cell_w = int(self.car_length)   # 40px
        self.cell_h = int(self.car_width)    # 20px
        self.n_cols = int(self.screen_width // self.cell_w)   # 25
        self.n_rows = int(self.screen_height // self.cell_h)  # 40
        
        # HRL: Keep selected discrete ROI index for debug/overlay.
        self.last_waypoint_action = -1  # Track previous action to detect changes
        
        # Stricter success criteria (for training realism)
        self.success_dist_threshold_px = 12.0
        self.success_angle_threshold_rad = np.radians(8.0)
        self.success_speed_threshold = 0.12  # m/s
        # HRL: when near final spot, switch from ROI navigation to exact parking pose alignment.
        self.parking_transition_distance_px = 100.0

        # Visualization toggles (debug overlays)
        self.show_grid_overlay = True
        self.grid_alpha = 55
        self.show_roi_overlay = True
        
        # Pygame
        self.screen = None
        self.clock = None
        
        self.rois = []  # Will be populated in reset() based on target

        # Action Space: Depends on control mode
        if self.mpc_mode == "hierarchical":
            # HRL: Discrete ROI selection (0-8) — 9 actions for 9 ROIs around target
            self.action_space = spaces.Discrete(9)
        else:
            # Shield & Pure RL: Continuous steering + acceleration
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32)
            )
        
        # Observation Space: 7 Nav + 16 LIDAR = 23 Dimensions
        # Nav: dx, dy, cos(angle_to_target), sin(angle_to_target), cos(angle_align), sin(angle_align), speed
        # LIDAR: 16 sector distances
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(23,),
            dtype=np.float32
        )

    # ROI SYSTEM HELPERS

    def _get_cell(self, x_px, y_px):
        """Which cell is this position in? Returns (col, row)"""
        col = int(np.clip(x_px // self.cell_w, 0, self.n_cols - 1))
        row = int(np.clip(y_px // self.cell_h, 0, self.n_rows - 1))
        return col, row
    
    def _get_cell_center(self, col, row):
        """Get pixel center of a cell"""
        cx = col * self.cell_w + self.cell_w // 2
        cy = row * self.cell_h + self.cell_h // 2
        return cx, cy
    
    def _build_world_grid_rois(self):
        """Build 3x3 ROIs anchored to world grid cell centers around current car cell."""
        col, row = self._get_cell(self.car_x, self.car_y)
        # Keep action mapping stable: center, axis neighbors, then diagonals.
        neighbor_offsets = [
            (0, 0),
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]

        rois = []
        for dc, dr in neighbor_offsets:
            c = int(np.clip(col + dc, 0, self.n_cols - 1))
            r = int(np.clip(row + dr, 0, self.n_rows - 1))
            cx, cy = self._get_cell_center(c, r)
            rois.append((float(cx), float(cy)))
        return rois

    # Map Generator 4-Section Parking Lot

    def _generate_parking_lot(self):
        """
        Realistic 4-Section Parking Lot (grid-aligned):
        - Upper: 10 spots (5 at π/2, 5 at -π/2) - perpendicular
        - Left: 10 spots at -3π/4 - angled toward bottom-left
        - Middle: 10 spots (5 at 0, 5 at π) - horizontal facing
        - Right: 10 spots at -π/4 - angled toward top-right
        All parking spot centers snap to grid cell centers (40px × 20px)
        """
        spots = []
        spot_width = self.car_width + 40  # 60px spacing
        spot_length = self.car_length + 20
        
        # UPPER SECTION: 10 perpendicular spots
        # Snap to grid: col=6 (x=260), col=12 (x=500)
        upper_y = 70  # snap: row=3 (y=70)
        for i in range(5):
            x = 260 + i * spot_width  # Starting at col=6 center (260)
            spots.append((float(x), float(upper_y), np.pi/2))  # Facing down
        for i in range(5):
            x = 500 + i * spot_width  # Starting at col=12 center (500)
            spots.append((float(x), float(upper_y), -np.pi/2))  # Facing up
        
        # LEFT SECTION: 10 angled spots at -3π/4
        left_x = 60  # col=1 center
        angled_spacing = spot_width / np.sin(np.pi/4)
        for i in range(10):
            y = 190 + i * (spot_length * 0.7)  # snap: row=9 baseline (y=190)
            if y < self.screen_height - 100:
                spots.append((float(left_x), float(y), -3*np.pi/4))  # Pointing bottom-left
        
        # MIDDLE SECTION: 10 horizontal spots in a vertical column
        # Snap to grid: col=12 (x=500)
        middle_x = 500  # col=12 center
        for i in range(5):
            y = 230 + i * spot_length  # snap: row=11 baseline (y=230)
            spots.append((float(middle_x), float(y), 0.0))  # Facing right
        for i in range(5):
            y = 230 + i * spot_length
            spots.append((float(middle_x), float(y + 30), np.pi))  # Facing left, offset
        
        # RIGHT SECTION: 10 angled spots at -π/4
        right_x = 940  # col=23 center (940 = 23*40 + 20)
        for i in range(10):
            y = 190 + i * (spot_length * 0.7)  # snap: row=9 baseline
            if y < self.screen_height - 100:
                spots.append((float(right_x), float(y), -np.pi/4))  # Pointing top-right
        
        return spots

    def _get_section_name(self, target_x, target_y):

        """Get section name based on target position."""
        if target_y < 150:
            return "Upper"
        elif target_x < 150:
            return "Left"
        elif target_x > self.screen_width - 150:
            return "Right"
        else:
            return "Middle"

    # CORE GYMNASIUM METHODS

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        # Reset episode metrics
        self.episode_mpc_overrides = 0
        self.episode_mpc_failures = 0
        self.episode_total_slack = 0
        self.episode_shield_activations = 0  # NEW: Track safety shield activations
        self.episode_reward = 0
        self.episode_success = False
        
        # Reset MPC
        if self.use_mpc:
            self.mpc_safety.reset()
            self.safety_shield.reset()
        
        # 1. Generate the 4-Section Parking Lot (always the same layout)
        self.parking_spots = self._generate_parking_lot()

        # 2. Pick a Section (Random or Forced for Curriculum)
        sections = {
            "Upper": [(x, y, a) for x, y, a in self.parking_spots if y < 150],
            "Left": [(x, y, a) for x, y, a in self.parking_spots if x < 150],
            "Right": [(x, y, a) for x, y, a in self.parking_spots if x > self.screen_width - 150],
            "Middle": [(x, y, a) for x, y, a in self.parking_spots if 150 <= x <= self.screen_width - 150 and y >= 150]
        }
        
        # Pick section (use force_section if set by curriculum trainer, else random)
        force_section = getattr(self, 'force_section', None)
        if force_section is not None and force_section in sections:
            self.current_scenario = force_section
        else:
            self.current_scenario = np.random.choice(list(sections.keys()))
        
        # Pick random spot within that section
        target_spot = sections[self.current_scenario][np.random.randint(0, len(sections[self.current_scenario]))]
        self.target_x, self.target_y, self.target_angle = target_spot
        
        # Set target in MPC controller (convert pixels to meters)
        if hasattr(self, 'mpc_safety') and hasattr(self.mpc_safety, 'set_target'):
            self.mpc_safety.set_target(
                self.target_x / self.pixels_per_meter,
                self.target_y / self.pixels_per_meter
            )
        
        # Find the index in parking_spots for obstacle generation
        target_idx = self.parking_spots.index(target_spot)
        occupancy = getattr(self, 'occupancy_ratio', 0.9)
        
        # 3. Spawn Ego Car in Driving Aisle (center of lot)
        self.car_speed = 0.0 
        self.step_count = 0
        
        self.last_waypoint_action = -1
        
        valid_spawn = False
        max_attempts = 1e8
        attempts = 0
        
        # Define driving aisle: horizontal lane in the middle
        aisle_y_min = 280
        aisle_y_max = 520
        aisle_x_min = 150
        aisle_x_max = 850
        
        # Wrap spawn + obstacles + validation in ONE loop
        # This ensures if spawn overlaps with obstacles, we actually resample
        while not valid_spawn and attempts < max_attempts:
            attempts += 1
            
            # Spawn in the driving aisle (center area)
            self.car_x = np.random.uniform(aisle_x_min, aisle_x_max)
            self.car_y = np.random.uniform(aisle_y_min, aisle_y_max)
            # Random initial heading
            self.car_angle = np.random.uniform(-np.pi, np.pi)

            # Check distance to target (not too close, not too far)
            dist_to_target = np.sqrt((self.car_x - self.target_x)**2 + (self.car_y - self.target_y)**2)
            valid_spawn = 300 < dist_to_target < 600
            
            if not valid_spawn:
                continue  # Distance check failed, try next spawn
            
            # 4. Populate obstacles AFTER knowing spawn position
            self.obstacles = []
            
            # Add occupancy-based obstacles
            for i, spot in enumerate(self.parking_spots):
                if i != target_idx and np.random.random() < occupancy:
                    self.obstacles.append(spot)
        
            # 4. FINAL spawn validation against ALL obstacles (WITH RESAMPLE IF FAILS)
            for ox, oy, _ in self.obstacles:
                if np.sqrt((self.car_x - ox)**2 + (self.car_y - oy)**2) < 60:
                    # Spawn position overlaps - resample (stay in loop)
                    valid_spawn = False
                    break


        # Initial values for normalization (use actual spawn-to-target deltas)
        # This makes reward scale independent of screen size and tied to actual task difficulty
        self.initial_delta_x = self.screen_width
        self.initial_delta_y = self.screen_height
        
        # Reset progress reward tracking
        self._prev_dist_to_target = None

        # World-grid ROIs for initial visualization and first action
        self.rois = self._build_world_grid_rois()
        
        observation = self._get_obs()
        info = self._get_info()
        
        if self.render_mode == "human":
            self._render_human()
            
        return observation, info
    
    def step_shield(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Safety Shield Mode: MPC only blocks bad actions (reactive safety).
        RL outputs desired action, shield checks if it's safe.
        If unsafe, MPC computes safe alternative.
        """
        self.reward_pygame = 0
        
        # Apply Actions (RL provides raw action)
        rl_steering = np.clip(action[0], -1.0, 1.0)
        rl_acceleration = np.clip(action[1], -1.0, 1.0)
        
        # Safety Shield Control: Pure reactive safety
        if self.use_mpc:
            # Convert RL action to physical units
            desired_steering = rl_steering * self.max_steering
            desired_accel = rl_acceleration * self.max_accel
            
            # Get current state [x, y, theta, v] in meters
            current_state_m = np.array([
                self.car_x / self.pixels_per_meter,
                self.car_y / self.pixels_per_meter,
                self.car_angle,
                self.car_speed
            ])
            
            # Convert OBB Obstacles to Multiple Circles
            circle_params = self._calculate_obstacle_circles()
            r_obs = circle_params['r_obs']
            d = circle_params['d']
            distance_to_target_m = circle_params['distance_to_target_m']
            self.obs_radius = r_obs
            
            # Select nearest obstacles
            obs_with_dist = [
                (obs_x_px, obs_y_px, obs_angle, 
                 (obs_x_px/self.pixels_per_meter - current_state_m[0])**2 + 
                 (obs_y_px/self.pixels_per_meter - current_state_m[1])**2)
                for obs_x_px, obs_y_px, obs_angle in self.obstacles
            ]
            obs_with_dist.sort(key=lambda o: o[3])
            nearest_obb = obs_with_dist[:2]
            
            # Add all 3 circles for each selected obstacle
            circles = []
            for obs_x_px, obs_y_px, obs_angle, _ in nearest_obb:
                obs_x_m = obs_x_px / self.pixels_per_meter
                obs_y_m = obs_y_px / self.pixels_per_meter
                
                circles.append((obs_x_m, obs_y_m, r_obs))
                front_x = obs_x_m + d * np.cos(obs_angle)
                front_y = obs_y_m + d * np.sin(obs_angle)
                circles.append((front_x, front_y, r_obs))
                rear_x = obs_x_m - d * np.cos(obs_angle)
                rear_y = obs_y_m - d * np.sin(obs_angle)
                circles.append((rear_x, rear_y, r_obs))
            
            nearest_obstacles = circles
            
            # Turn off shield when very close to target - let RL squeeze in freely
            if distance_to_target_m < 5.0:
                pass
                # nearest_obstacles = []
            
            # Calculate minimum distance to obstacles
            min_dist = float('inf')
            if self.shield_enabled and nearest_obstacles:
                for obs_x, obs_y, obs_r in nearest_obstacles:
                    dist = np.sqrt((obs_x - current_state_m[0])**2 + (obs_y - current_state_m[1])**2)
                    min_dist = min(min_dist, dist)
            
            # SAFETY SHIELD: Activate when obstacles are within MPC horizon
            shield_active = False
            shield_steering, shield_accel = desired_steering, desired_accel
            
            if min_dist < self.mpc_activation_distance:
                # ACTIVATE SAFETY SHIELD when close enough to obstacles
                self.safety_shield.set_obstacles(nearest_obstacles)
                shield_steering, shield_accel = self.safety_shield.compute_control(
                    current_state_m,
                    desired_steering=desired_steering,
                    desired_accel=desired_accel
                )
                shield_active = True
                self.episode_shield_activations += 1
            else:
                # Obstacles too far - use RL directly
                shield_steering = desired_steering
                shield_accel = desired_accel
            
            steering_action = shield_steering
            acceleration_action = shield_accel
            
            # Track metrics
            self.last_mpc_metrics = {
                'was_overridden': shield_active,
                'override_distance': 0.0,
                'solver_failed': False,
                'shield_active': shield_active
            }
        else:
            steering_action = rl_steering * self.max_steering
            acceleration_action = rl_acceleration * self.max_accel
            self.last_mpc_metrics = {'was_overridden': False, 'override_distance': 0.0, 'solver_failed': False}
        
        # Store for rendering
        self.last_steering_action = steering_action
        self.last_acceleration_action = acceleration_action
        
        # Physics Update
        self._update_physics(steering_action, acceleration_action)
        self.step_count += 1
        
        obs = self._get_obs()
        info = self._get_info()
        
        # Reward Calculation
        reward = self.compute_reward()
        self.episode_reward += reward
        
        # Penalty for shield activation (encourage RL to learn better policy)
        if self.use_mpc and hasattr(self, 'last_mpc_metrics'):
            if self.last_mpc_metrics['shield_active']:
                # Squared difference penalty (normalized by max control ranges)
                steering_diff = (desired_steering - shield_steering) / (self.max_steering + 1e-6)
                accel_diff = (desired_accel - shield_accel) / (self.max_accel + 1e-6)
                action_diff_sq = np.sqrt(steering_diff**2 + accel_diff**2)
                shield_penalty = 0.5 * action_diff_sq
                reward -= shield_penalty
        
        terminated = False
        
        # 1. Collision Check
        if self._has_crashed() or self._hit_obstacle():
            self._last_hit_obstacle = self._hit_obstacle()
            reward += self.collision_penalty
            terminated = True
        
        # 2. Success Check
        if info['is_success']:
            reward += 1000.0
            self.episode_success = True
            terminated = True 

        truncated = False
        if self.step_count >= self.max_episode_steps:
            truncated = True
        
        # Log episode metrics when episode ends
        if terminated or truncated:
            self._log_episode_metrics()
            proximity_cost = self._compute_proximity_cost()
            steering_action = getattr(self, 'last_steering_action', 0.0)
            print(f"Episode ended at step {self.step_count}: "
                  f"pos=({self.car_x:.1f},{self.car_y:.1f}), "
                  f"crashed={self._has_crashed()}, "
                  f"hit_obs={self._hit_obstacle()}, "
                  f"success={info['is_success']}, "
                  f"proximity_cost={proximity_cost:.4f}, "
                  f"steering={steering_action:.2f}, "
                  f"orientation={self.car_angle:.2f} rad, "
                  f"reward={reward:.3f}")
            
        self.reward_pygame = reward

        if self.render_mode == "human":
            self._render_human()

        return obs, reward, terminated, truncated, info
    
    def step_HRL(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Hierarchical RL: RL picks ROI index, MPC executes control to that ROI.
        """
        self.reward_pygame = 0

        # 1) RL decides next ROI from local world-grid neighborhood.
        self.rois = self._build_world_grid_rois()
        action_val = np.atleast_1d(action)[0]
        roi_idx = int(np.clip(action_val, 0, len(self.rois) - 1))
        roi_x, roi_y = self.rois[roi_idx] # center of target cell in pixels
        self.last_waypoint_action = roi_idx

        # 2) Build minimal MPC state + ROI reference.
        current_state_m = np.array([
            self.car_x / self.pixels_per_meter,
            self.car_y / self.pixels_per_meter,
            self.car_angle,
            self.car_speed
        ])
        dist_to_final_target_px = np.sqrt(
            (self.car_x - self.target_x) ** 2 +
            (self.car_y - self.target_y) ** 2
        )
        use_parking_pose = dist_to_final_target_px <= self.parking_transition_distance_px # currently 50px is 5meters

        if use_parking_pose:
            # Near target: force exact parking pose (position + heading).
            reference_traj_m = np.array([
                [
                    self.target_x / self.pixels_per_meter,
                    self.target_y / self.pixels_per_meter,
                    self.target_angle,
                    0.0,
                ]
            ], dtype=np.float32)
        else:
            # Far from target: navigate by ROI position only (no heading lock).
            reference_traj_m = np.array([
                [
                    roi_x / self.pixels_per_meter,
                    roi_y / self.pixels_per_meter,
                    self.car_angle,
                    self.car_speed,
                ]
            ], dtype=np.float32)
        
        # 3) Update MPC obstacles (nearest 2 OBBs -> 3-circle model each).
        circle_params = self._calculate_obstacle_circles()
        r_obs = circle_params['r_obs']
        d = circle_params['d']

        obs_with_dist = [
            (obs_x_px, obs_y_px, obs_angle, 
             (obs_x_px/self.pixels_per_meter - current_state_m[0])**2 + 
             (obs_y_px/self.pixels_per_meter - current_state_m[1])**2)
            for obs_x_px, obs_y_px, obs_angle in self.obstacles
        ]
        obs_with_dist.sort(key=lambda o: o[3])
        nearest_obb = obs_with_dist[:2]

        obstacles_m = []
        for obs_x_px, obs_y_px, obs_angle, _ in nearest_obb:
            obs_x_m = obs_x_px / self.pixels_per_meter
            obs_y_m = obs_y_px / self.pixels_per_meter

            obstacles_m.append((obs_x_m, obs_y_m, r_obs))
            front_x = obs_x_m + d * np.cos(obs_angle)
            front_y = obs_y_m + d * np.sin(obs_angle)
            obstacles_m.append((front_x, front_y, r_obs))
            rear_x = obs_x_m - d * np.cos(obs_angle)
            rear_y = obs_y_m - d * np.sin(obs_angle)
            obstacles_m.append((rear_x, rear_y, r_obs))

        self.mpc_safety.set_obstacles(obstacles_m)
        self._last_reference_traj_m = reference_traj_m

        # 4) MPC executes low-level control.
        try:
            steering_action, acceleration_action = self.mpc_safety.compute_control(
                current_state_m,
                reference_traj_m,
                ignore_target_heading_velocity=(not use_parking_pose),
            )
            mpc_failed = False
        except Exception as e:
            steering_action = 0.0
            acceleration_action = -0.5 * self.max_accel
            mpc_failed = True
            self.mpc_safety.reset()
            print(f"  ❌ MPC FAILED (step {self.step_count}): {str(e)[:100]}")
        
        self.last_mpc_metrics = {
            'was_overridden': True,
            'override_distance': 0.0,
            'solver_failed': mpc_failed,
            'shield_active': True
        }
        
        # Store for rendering
        self.last_steering_action = steering_action
        self.last_acceleration_action = acceleration_action
        
        # Physics Update
        self._update_physics(steering_action, acceleration_action)
        self.step_count += 1
        
        obs = self._get_obs()
        info = self._get_info()
        
        # Reward Calculation
        reward = self.compute_reward()
        self.episode_reward += reward
        
        terminated = False
        
        # 1. Collision Check
        if self._has_crashed() or self._hit_obstacle():
            self._last_hit_obstacle = self._hit_obstacle()
            reward += self.collision_penalty
            terminated = True
        
        # 2. Success Check
        if info['is_success']:
            reward += 1000.0
            self.episode_success = True
            terminated = True 

        truncated = False
        if self.step_count >= self.max_episode_steps:
            truncated = True
        
        # Log episode metrics when episode ends
        if terminated or truncated:
            self._log_episode_metrics()
            proximity_cost = self._compute_proximity_cost()
            steering_action = getattr(self, 'last_steering_action', 0.0)
            print(f"Episode ended at step {self.step_count}: "
                  f"pos=({self.car_x:.1f},{self.car_y:.1f}), "
                  f"crashed={self._has_crashed()}, "
                  f"hit_obs={self._hit_obstacle()}, "
                  f"success={info['is_success']}, "
                  f"proximity_cost={proximity_cost:.4f}, "
                  f"steering={steering_action:.2f}, "
                  f"orientation={self.car_angle:.2f} rad, "
                  f"reward={reward:.3f}")
            
        self.reward_pygame = reward

        if self.render_mode == "human":
            self._render_human()

        return obs, reward, terminated, truncated, info
    
    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Main step function - delegates to appropriate implementation.
        - If use_mpc=False: Use pure RL (no MPC) - expects continuous [steering, accel]
        - If mpc_mode="shield": Use safety shield (reactive) - expects continuous [steering, accel]
        - If mpc_mode="hierarchical": Use hierarchical RL - expects discrete ROI index (0-8)
        """
        if not self.use_mpc:
            # Pure RL - no MPC interference (continuous)
            return self._step_pure_rl(action)
        elif self.mpc_mode == "shield":
            # Safety shield - MPC blocks bad actions (continuous)
            return self.step_shield(action)
        elif self.mpc_mode == "hierarchical":
            # Hierarchical - RL picks ROI, MPC executes (discrete 0-8)
            return self.step_HRL(action)
        else:
            raise ValueError(f"Unknown mpc_mode: {self.mpc_mode}")
    
    def _step_pure_rl(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Pure RL without any MPC - baseline implementation."""
        self.reward_pygame = 0
        
        # Apply Actions (RL provides raw action)
        rl_steering = np.clip(action[0], -1.0, 1.0)
        rl_acceleration = np.clip(action[1], -1.0, 1.0)
        
        steering_action = rl_steering * self.max_steering
        acceleration_action = rl_acceleration * self.max_accel
        self.last_mpc_metrics = {'was_overridden': False, 'override_distance': 0.0, 'solver_failed': False}
        
        # Store for rendering
        self.last_steering_action = steering_action
        self.last_acceleration_action = acceleration_action
        
        # Physics Update
        self._update_physics(steering_action, acceleration_action)
        self.step_count += 1
        
        obs = self._get_obs()
        info = self._get_info()
        
        # Reward Calculation
        reward = self.compute_reward()
        self.episode_reward += reward
        
        terminated = False
        
        # 1. Collision Check
        if self._has_crashed() or self._hit_obstacle():
            self._last_hit_obstacle = self._hit_obstacle()
            reward += self.collision_penalty
            terminated = True
        
        # 2. Success Check
        if info['is_success']:
            reward += 1000.0
            self.episode_success = True
            terminated = True 

        truncated = False
        if self.step_count >= self.max_episode_steps:
            truncated = True
        
        # Log episode metrics when episode ends
        if terminated or truncated:
            self._log_episode_metrics()
            proximity_cost = self._compute_proximity_cost()
            steering_action = getattr(self, 'last_steering_action', 0.0)
            print(f"Episode ended at step {self.step_count}: "
                  f"pos=({self.car_x:.1f},{self.car_y:.1f}), "
                  f"crashed={self._has_crashed()}, "
                  f"hit_obs={self._hit_obstacle()}, "
                  f"success={info['is_success']}, "
                  f"proximity_cost={proximity_cost:.4f}, "
                  f"steering={steering_action:.2f}, "
                  f"orientation={self.car_angle:.2f} rad, "
                  f"reward={reward:.3f}")
            
        self.reward_pygame = reward

        if self.render_mode == "human":
            self._render_human()

        return obs, reward, terminated, truncated, info

    # Perception section radars

    def _get_radar_sectors(self, debug=False):
        """
        Divides the world into 16 angular sectors around the car (360/16 = 22.5° each).
        Returns the distance to the CLOSEST obstacle in each sector.
        Index 0 = Rear-Left (-π), increases counter-clockwise, Index 8 = Front (0°)
        """
        sector_dists = np.ones(self.num_rays, dtype=np.float32) * self.lidar_range
        if debug:
            print(f"\n=== RADAR DEBUG (car at {self.car_x:.1f}, {self.car_y:.1f}, angle={self.car_angle:.2f}) ===")

        for i in range(self.num_rays):
            local_angle = ((i / self.num_rays) * (2 * np.pi)) - np.pi
            ray_theta = self.car_angle + local_angle
            ray_dir = np.array([np.cos(ray_theta), np.sin(ray_theta)], dtype=np.float32)

            # Distance to walls along this ray
            wall_dist = self.lidar_range
            dx, dy = ray_dir
            if abs(dx) > 1e-4:
                dist_to_wall = (self.screen_width - self.car_x) / dx if dx > 0 else -self.car_x / dx
                if dist_to_wall > 0:
                    wall_dist = min(wall_dist, dist_to_wall)

            if abs(dy) > 1e-4:
                dist_to_wall = (self.screen_height - self.car_y) / dy if dy > 0 else -self.car_y / dy
                if dist_to_wall > 0:
                    wall_dist = min(wall_dist, dist_to_wall)

            min_dist = wall_dist

            # OBB intersection for parking obstacles
            origin = np.array([self.car_x, self.car_y], dtype=np.float32)
            for ox, oy, o_ang in self.obstacles:
                hit = self._ray_distance_to_obb(
                    origin=origin,
                    direction=ray_dir,
                    center=(ox, oy),
                    angle=o_ang,
                    width=self.car_width,
                    length=self.car_length,
                )
                if hit is not None and hit < min_dist:
                    min_dist = hit
            


            min_dist = max(0.0, min(min_dist, self.lidar_range))
            sector_dists[i] = min_dist

            if debug:
                print(f"  Sector {i:2d} (angle {np.degrees(local_angle):7.1f}°): dist={min_dist:7.1f}px, norm={min_dist/self.lidar_range:.3f}")

        return sector_dists / self.lidar_range

    def _get_obs(self):
        # 1. Navigation State (7 dims) - To goal/parking spot
        dx = self.target_x - self.car_x
        dy = self.target_y - self.car_y

        # Transform to local frame
        dx_local =  dx * np.cos(self.car_angle) + dy * np.sin(self.car_angle)
        dy_local = -dx * np.sin(self.car_angle) + dy * np.cos(self.car_angle)

        # Normalize
        dx_local /= self.screen_width
        dy_local /= self.screen_height

        # Angles
        angle_to_target = np.arctan2(dy, dx) - self.car_angle
        angle_to_target = (angle_to_target + np.pi) % (2*np.pi) - np.pi
        
        angle_align = self.target_angle - self.car_angle
        angle_align = (angle_align + np.pi) % (2*np.pi) - np.pi

        nav_state = np.array([
            dx_local, dy_local,
            np.cos(angle_to_target), np.sin(angle_to_target),
            np.cos(angle_align), np.sin(angle_align),
            self.car_speed / self.max_speed
        ], dtype=np.float32)
        
        # 2. Perception State (16 dims) - Sector Radar (cached for reuse in reward)
        radar_state = self._get_radar_sectors(debug=self.debug_radar)
        self._last_radar = radar_state  # Cache for compute_reward() to avoid double computation
        
        # Combine into 23D vector: nav(7) + radar(16)
        return np.concatenate((nav_state, radar_state))

    # REWARD LOGIC
    
    def compute_reward(self) -> float:
        # BUG1 FIX: Changed reward to include progress + time penalty + obstacle penalty
        proximity_cost = self._compute_proximity_cost()
        # Distances for progress terms
        curr_dist_to_target = np.sqrt((self.car_x - self.target_x)**2 + (self.car_y - self.target_y)**2)
        
        # PROGRESS REWARD
        prev_target_dist = getattr(self, '_prev_dist_to_target', None)

        target_progress_reward = 0.0

        if prev_target_dist is not None:
            target_progress = (prev_target_dist - curr_dist_to_target)/(prev_target_dist + 1e-6)
            target_progress_reward = target_progress * 0.15 

        progress_reward = target_progress_reward

        self._prev_dist_to_target = curr_dist_to_target
        
        # TRACKING REWARD: Goal alignment
        tracking_reward = 1.0 - np.cbrt(proximity_cost)  # 0 to 1
        
        # TIME PENALTY: Force commitment (prevent freezing)
        time_penalty = -0.01  # Tiny penalty per step
        
        # Total reward
        reward = tracking_reward + progress_reward + time_penalty
        
        return float(reward)

    def _compute_proximity_cost(self) -> float:
        # Position error
        error_x_raw = self.car_x - self.target_x
        error_y_raw = self.car_y - self.target_y
        
        error_delta_x = abs(error_x_raw / (self.initial_delta_x + 1e-6))
        error_delta_y = abs(error_y_raw / (self.initial_delta_y + 1e-6))
        
        # Angle error
        angle_diff = self.car_angle - self.target_angle
        angle_diff = ((angle_diff + np.pi) % (2*np.pi)) - np.pi
        error_angle = abs(angle_diff) / np.pi

        # Velocity error
        error_velocity = abs(self.car_speed) / (self.max_speed + 1e-6)
        
        # Unified cost: position (0.35) + angle (0.35) + obstacles (0.25) + velocity (0.05)
        errors = np.array([error_delta_x, error_delta_y, error_angle, error_velocity])
        weighted_error_sum = np.dot(errors, self.reward_weights)
        
        return np.power(weighted_error_sum + 1e-6, self.reward_p_norm)

    def _is_success(self) -> bool:
        """Success: car is in ROI 0 (target) with correct angle"""
        # Success is always evaluated against final parking target pose
        dist_to_target = np.sqrt(
            (self.car_x - self.target_x)**2 +
            (self.car_y - self.target_y)**2
        )

        angle_diff = self.car_angle - self.target_angle
        angle_diff = ((angle_diff + np.pi) % (2 * np.pi)) - np.pi

        return (
            dist_to_target < self.success_dist_threshold_px and
            abs(angle_diff) < self.success_angle_threshold_rad and
            abs(self.car_speed) < self.success_speed_threshold
        )

    def _get_info(self) -> Dict:
        return {
            'is_success': self._is_success(),
            'proximity_cost': self._compute_proximity_cost(),
            'steps': self.step_count,
            'scenario': self.current_scenario,
            'hit_obstacle': self._hit_obstacle(),
            'hit_boundary': self._has_crashed()
        }

    # PHYSICS & OBB COLLISION

    def _update_physics(self, steering, acceleration):
        self.car_speed += acceleration * self.dt
        # Limit forward and reverse speeds - same limit for both
        max_reverse_speed = self.max_speed  # Reverse same as forward speed
        self.car_speed = np.clip(self.car_speed, -max_reverse_speed, self.max_speed)
        
        if abs(self.car_speed) > 0.01:
            L_meters = self.car_length / self.pixels_per_meter
            angular_velocity = (self.car_speed / L_meters) * np.tan(steering)
            self.car_angle += angular_velocity * self.dt
            self.car_angle = (self.car_angle + np.pi) % (2 * np.pi) - np.pi
        
        speed_pixels = self.car_speed * self.pixels_per_meter * self.dt
        self.car_x += speed_pixels * np.cos(self.car_angle)
        self.car_y += speed_pixels * np.sin(self.car_angle) # for the pygame

    def _get_rect_corners(self, x, y, angle, width, length):
        """Get corners of a rotated rectangle (CCW order for collision)."""
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s], [s, c]])
        l2, w2 = length / 2, width / 2
        # CCW order for correct cross-product test
        corners = np.array([
            [l2, w2],      # front-right
            [-l2, w2],     # front-left
            [-l2, -w2],    # rear-left
            [l2, -w2],     # rear-right
        ])
        return (corners @ R.T) + np.array([x, y])

    def _is_point_inside_rect(self, point, rect_corners):
        """Check if point is inside rectangle using cross-product (CCW test)."""
        n = len(rect_corners)
        for i in range(n):
            p1 = rect_corners[i]
            p2 = rect_corners[(i + 1) % n]
            edge = p2 - p1
            vec = point - p1
            # CCW test: cross product must be non-negative for all edges
            if edge[0] * vec[1] - edge[1] * vec[0] < -1e-6:  # small epsilon for numerical stability
                return False
        return True

    def _obb_collision_sat(self, corners1, corners2) -> bool:
        """
        Separating Axis Theorem (SAT) for OBB-vs-OBB collision.
        Returns True if rectangles overlap, False otherwise.
        Handles all overlap cases including the "plus sign" edge case.
        """
        def _project_polygon(polygon, axis):
            """Project polygon corners onto axis, return (min, max)."""
            dots = np.dot(polygon, axis)
            return np.min(dots), np.max(dots)
        
        def _axis_separating(poly1, poly2, axis):
            """Check if axis separates the two polygons."""
            min1, max1 = _project_polygon(poly1, axis)
            min2, max2 = _project_polygon(poly2, axis)
            return max1 < min2 or max2 < min1
        
        # Test axes from both rectangles (perpendiculars to their edges)
        for i in range(4):
            edge = corners2[(i + 1) % 4] - corners2[i]
            axis = np.array([-edge[1], edge[0]])  # Perpendicular
            axis = axis / (np.linalg.norm(axis) + 1e-8)
            if _axis_separating(corners1, corners2, axis):
                return False  # Found separating axis, no collision
        
        for i in range(4):
            edge = corners1[(i + 1) % 4] - corners1[i]
            axis = np.array([-edge[1], edge[0]])  # Perpendicular
            axis = axis / (np.linalg.norm(axis) + 1e-8)
            if _axis_separating(corners1, corners2, axis):
                return False  # Found separating axis, no collision
        
        return True  # No separating axis found, rectangles overlap
    
    def _hit_obstacle(self) -> bool:
        """Precise SAT-based OBB collision check against parking spots and large obstacles."""
        ego = self._get_rect_corners(self.car_x, self.car_y, self.car_angle, self.car_width, self.car_length)
        
        # Check parking spot obstacles using SAT
        if self.obstacles:
            for ox, oy, o_ang in self.obstacles:
                obs = self._get_rect_corners(ox, oy, o_ang, self.car_width, self.car_length)
                if self._obb_collision_sat(ego, obs):
                    return True
        
        return False

    def _has_crashed(self) -> bool:
        """Check if car hit screen boundaries."""
        ego = self._get_rect_corners(self.car_x, self.car_y, self.car_angle, self.car_width, self.car_length)
        for x, y in ego:
            if x < 0 or x > self.screen_width or y < 0 or y > self.screen_height:
                return True
        return False

    def _ray_distance_to_obb(self, origin, direction, center, angle, width, length):
        """Return distance from ray origin along direction to the first hit on OBB, or None."""
        corners = self._get_rect_corners(center[0], center[1], angle, width, length)
        min_dist = None

        def cross(a, b):
            return a[0] * b[1] - a[1] * b[0]

        for i in range(len(corners)):
            p1 = corners[i]
            p2 = corners[(i + 1) % len(corners)]
            edge = p2 - p1
            denom = cross(direction, edge)
            if abs(denom) < 1e-8:
                continue  # Parallel, skip
            t = cross(p1 - origin, edge) / denom
            u = cross(p1 - origin, direction) / denom
            if t >= 0 and 0 <= u <= 1:
                if min_dist is None or t < min_dist:
                    min_dist = t

        return min_dist

    # RENDERING

    def _calculate_obstacle_circles(self, distance_to_target_m=None):
        """
        Calculate obstacle circle parameters (margin, radius, placement distance).
        Single source of truth - called by step(), step_RL_for_MPC(), and _draw_mpc_circles().
        """
        if distance_to_target_m is None:
            distance_to_target = np.sqrt(
                (self.car_x - self.target_x)**2 + (self.car_y - self.target_y)**2
            )
            distance_to_target_m = distance_to_target / self.pixels_per_meter
        
        # Dynamic margin logic
        if distance_to_target_m > 15.0:
            margin = 0.0
        else:
            margin = 0.0
        
        car_length_m = self.car_length / self.pixels_per_meter
        r_obs = 1.0 + margin  # Obstacle circle radius
        d = car_length_m / 2   # Half-length placement
        
        return {
            'margin': margin,
            'r_obs': r_obs,
            'd': d,
            'distance_to_target_m': distance_to_target_m
        }

    def _draw_vehicle(self, x, y, angle, color, is_ghost=False):
        corners = self._get_rect_corners(x, y, angle, self.car_width, self.car_length)
        if is_ghost:
            s = pygame.Surface((self.screen_width, self.screen_height), pygame.SRCALPHA)
            pygame.draw.polygon(s, color, corners)
            self.screen.blit(s, (0, 0))
        else:
            pygame.draw.polygon(self.screen, color, corners)
            # Headlights
            fx = x + (self.car_length / 2) * np.cos(angle)
            fy = y + (self.car_length / 2) * np.sin(angle)
            pygame.draw.circle(self.screen, (255, 255, 0), (int(fx), int(fy)), 3)

    def _draw_mpc_circles(self):
        """Draw the 3-circle collision detection model used by MPC"""
        # Get circle parameters (shared across step, step_RL_for_MPC, and visualization)
        circle_params = self._calculate_obstacle_circles()
        r_obs_m = circle_params['r_obs']
        d_m = circle_params['d']
        
        # Convert to pixels for rendering
        r_obs_px = r_obs_m * self.pixels_per_meter
        d_px = d_m * self.pixels_per_meter
        
        # Draw EGO car radius (single circle - safety check zone)
        ego_radius_m = 2.0  # Matches mpc_safety_shield.py car_radius (circumscribing circle)
        ego_radius_px = ego_radius_m * self.pixels_per_meter
        pygame.draw.circle(self.screen, (100, 200, 255), (int(self.car_x), int(self.car_y)), int(ego_radius_px), 2)
        
        # Draw obstacle circles (3 per obstacle)
        for ox, oy, o_ang in self.obstacles:
            # Center circle
            pygame.draw.circle(self.screen, (255, 100, 100), (int(ox), int(oy)), int(r_obs_px), 2)
            
            # Front circle
            front_x = ox + d_px * np.cos(o_ang)
            front_y = oy + d_px * np.sin(o_ang)
            pygame.draw.circle(self.screen, (255, 150, 100), (int(front_x), int(front_y)), int(r_obs_px), 1)
            
            # Rear circle
            rear_x = ox - d_px * np.cos(o_ang)
            rear_y = oy - d_px * np.sin(o_ang)
            pygame.draw.circle(self.screen, (100, 150, 255), (int(rear_x), int(rear_y)), int(r_obs_px), 1)

    def _draw_grid_overlay(self):
        """Draw transparent grid overlay (one cell = one car footprint)."""
        if not self.show_grid_overlay:
            return

        overlay = pygame.Surface((self.screen_width, self.screen_height), pygame.SRCALPHA)

        # Vertical lines
        for col in range(self.n_cols + 1):
            x = int(col * self.cell_w)
            is_major = (col % 5 == 0)
            alpha = min(255, self.grid_alpha + (25 if is_major else 0))
            color = (130, 130, 130, alpha)
            width = 2 if is_major else 1
            pygame.draw.line(overlay, color, (x, 0), (x, self.screen_height), width)

        # Horizontal lines
        for row in range(self.n_rows + 1):
            y = int(row * self.cell_h)
            is_major = (row % 5 == 0)
            alpha = min(255, self.grid_alpha + (25 if is_major else 0))
            color = (130, 130, 130, alpha)
            width = 2 if is_major else 1
            pygame.draw.line(overlay, color, (0, y), (self.screen_width, y), width)

        self.screen.blit(overlay, (0, 0))

    def _draw_roi_overlay(self):
        """Draw ROI cells and highlight selected ROI for HRL debugging."""
        if not self.show_roi_overlay or not self.rois:
            return

        overlay = pygame.Surface((self.screen_width, self.screen_height), pygame.SRCALPHA)
        selected_idx = self.last_waypoint_action
        font = pygame.font.Font(None, 18)

        for idx, (rx, ry) in enumerate(self.rois):
            rect = pygame.Rect(0, 0, int(self.cell_w), int(self.cell_h))
            rect.center = (int(rx), int(ry))

            if idx == selected_idx:
                fill = (255, 220, 80, 95)
                border = (255, 230, 120, 255)
                width = 3
            elif idx == 0:
                fill = (0, 220, 120, 75)
                border = (60, 255, 170, 255)
                width = 2
            else:
                fill = (120, 180, 255, 45)
                border = (130, 190, 255, 170)
                width = 1

            pygame.draw.rect(overlay, fill, rect)
            pygame.draw.rect(overlay, border, rect, width)

            label = font.render(f"R{idx}", True, (240, 240, 240))
            label_rect = label.get_rect(center=(int(rx), int(ry)))
            overlay.blit(label, label_rect)

        # Draw line from ego to selected ROI
        if 0 <= selected_idx < len(self.rois):
            sx, sy = self.rois[selected_idx]
            pygame.draw.line(
                overlay,
                (255, 240, 120, 220),
                (int(self.car_x), int(self.car_y)),
                (int(sx), int(sy)),
                2,
            )

        self.screen.blit(overlay, (0, 0))

    def _draw_hrl_trajectory(self):
        """Draw HRL reference trajectory (computed ROI path)"""
        if hasattr(self, '_last_reference_traj_m') and self._last_reference_traj_m is not None:
            # Convert from meters to pixels
            traj_px = self._last_reference_traj_m.copy()
            traj_px[:, 0] *= self.pixels_per_meter  # X position: meters -> pixels
            traj_px[:, 1] *= self.pixels_per_meter  # Y position: meters -> pixels
            
            # Draw trajectory as connected line (bright green for HRL)
            for i in range(len(traj_px) - 1):
                x1, y1 = int(traj_px[i, 0]), int(traj_px[i, 1])
                x2, y2 = int(traj_px[i + 1, 0]), int(traj_px[i + 1, 1])
                
                # Color gradient: bright green (near) to yellow (far)
                color_ratio = i / len(traj_px)
                color = (int(100 * color_ratio), 255, int(100 * (1 - color_ratio)))  # Green -> Yellow
                pygame.draw.line(self.screen, color, (x1, y1), (x2, y2), 3)  # Thicker line
                
                # Draw circles every 3 steps
                if i % 3 == 0:
                    pygame.draw.circle(self.screen, (0, 255, 0), (x1, y1), 5)  # Green circles

    def _draw_mpc_trajectory(self):
        """Draw MPC predicted trajectory if available"""
        if hasattr(self.safety_shield, 'X_sol') and self.safety_shield.X_sol is not None:
            N = self.safety_shield.horizon
            X_traj = self.safety_shield.X_sol.reshape((N + 1, self.safety_shield.n_state))
            
            # Convert from meters to pixels
            traj_px = X_traj.copy()
            traj_px[:, 0] *= self.pixels_per_meter  # X position: meters -> pixels
            traj_px[:, 1] *= self.pixels_per_meter  # Y position: meters -> pixels
            
            # Draw trajectory as connected line
            for i in range(len(traj_px) - 1):
                x1, y1 = int(traj_px[i, 0]), int(traj_px[i, 1])
                x2, y2 = int(traj_px[i + 1, 0]), int(traj_px[i + 1, 1])
                
                # Color gradient: green (near) to red (far)
                color_ratio = i / len(traj_px)
                color = (int(255 * color_ratio), int(255 * (1 - color_ratio)), 100)
                pygame.draw.line(self.screen, color, (x1, y1), (x2, y2), 2)
                
                # Draw circles every 5 steps
                if i % 5 == 0:
                    pygame.draw.circle(self.screen, (200, 200, 50), (x1, y1), 4)

    def _render_human(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption(f"Parking PPO - {self.current_scenario}")
            pygame.font.init()

        self.screen.fill((40, 40, 40))

        # Draw transparent debug grid first
        self._draw_grid_overlay()
        
        # Draw section labels
        font = pygame.font.Font(None, 24)
        labels = [
            ("UPPER", self.screen_width // 2, 30),
            ("LEFT", 40, self.screen_height // 2),
            ("MIDDLE", self.screen_width // 2, self.screen_height // 2),
            ("RIGHT", self.screen_width - 40, self.screen_height // 2),
        ]
        for text, x, y in labels:
            surf = font.render(text, True, (80, 80, 80))
            rect = surf.get_rect(center=(x, y))
            self.screen.blit(surf, rect)
        
        # Draw Parking Spot Markers
        for x, y, angle in self.parking_spots:
            corners = self._get_rect_corners(x, y, angle, self.car_width + 5, self.car_length + 5)
            pygame.draw.polygon(self.screen, (100, 100, 100), corners, 1)

        # Draw Target (Green ghost)
        self._draw_vehicle(self.target_x, self.target_y, self.target_angle, (0, 255, 0, 100), is_ghost=True)

        # Draw ROI overlay (selected ROI highlighted)
        if self.mpc_mode == "hierarchical":
            self._draw_roi_overlay()
        
        # Draw Obstacles (Red cars)
        for ox, oy, o_ang in self.obstacles:
            self._draw_vehicle(ox, oy, o_ang, (180, 50, 50))
        

        # Draw Ego (Cyan)
        self._draw_vehicle(self.car_x, self.car_y, self.car_angle, (0, 200, 255))
        
        # Draw MPC Collision Detection Circles (safety zones)
        self._draw_mpc_circles()
        
        # Draw trajectories based on mode
        if self.mpc_mode == "hierarchical":
            # HRL Mode: Draw ROI-based reference trajectory
            self._draw_hrl_trajectory()
        else:
            # Shield/Pure RL Mode: Draw MPC safety shield trajectory
            self._draw_mpc_trajectory()
        
        # Draw Radar Sectors (Yellow)
        radar = self._get_radar_sectors(debug=self.debug_radar)
        angles = [((i / self.num_rays) * (2 * np.pi)) - np.pi for i in range(self.num_rays)]
        for i, dist in enumerate(radar):
            ray_len = dist * self.lidar_range
            ray_theta = self.car_angle + angles[i]
            ex = self.car_x + ray_len * np.cos(ray_theta)
            ey = self.car_y + ray_len * np.sin(ray_theta)
            # Color based on distance (red=close, yellow=far)
            color = (255, int(255 * dist), 0)
            pygame.draw.line(self.screen, color, (self.car_x, self.car_y), (ex, ey), 2)

        # HUD (expanded like env_backup.py)
        font = pygame.font.Font(None, 28)
        
        # Calculate display values
        dx = self.car_x - self.target_x
        dy = self.car_y - self.target_y
        current_dist = np.sqrt(dx*dx + dy*dy)
        angle_diff = self.car_angle - self.target_angle
        angle_diff = ((angle_diff + np.pi) % (2 * np.pi)) - np.pi
        angle_deg = np.degrees(angle_diff)
        proximity_cost = self._compute_proximity_cost()
        is_parked = self._is_success()
        steering_angle = getattr(self, 'last_steering_action', 0.0)
        acceleration = getattr(self, 'last_acceleration_action', 0.0)

        if not self.use_mpc:
            mpc_tracking_mode = "OFF (Pure RL)"
        elif self.mpc_mode == "shield":
            mpc_tracking_mode = "Safety Shield (Reactive)"
        else:
            mpc_tracking_mode = "TRAJECTORY"
        
        info_lines = [
            f"Scenario: {self.current_scenario}",
            f"Distance: {current_dist:.1f} px",
            f"Angle Diff: {angle_deg:.1f} deg",
            f"Steps: {self.step_count}",
            f"Status: {'PARKED' if is_parked else 'PARKING'}",
            f"ROI Selected: R{self.last_waypoint_action}" if self.last_waypoint_action >= 0 else "ROI Selected: None",
            f"MPC Tracking: {mpc_tracking_mode}",
            f"Proximity Cost: {proximity_cost:.4f}",
            f"Steering: {steering_angle:.2f} rad",
            f"Acceleration: {acceleration:.2f} m/s²",
            f"Speed: {self.car_speed:.2f} m/s",
            f"Reward: {self.reward_pygame:.2f}",
            # "",
            # "=== MPC COLLISION MODEL ===",
            # f"🔵 Light Blue: Ego car radius",
            # f"🔴 Red: Obstacle centers",
            # f"🟠 Orange: Obstacle fronts",
            # f"🔵 Light Blue (small): Obstacle rears",
            # f"🟢 Green→Red: MPC trajectory",
        ]
        for i, line in enumerate(info_lines):
            surf = font.render(line, True, (255, 255, 255))
            self.screen.blit(surf, (10, 10 + i * 25))

        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])

    def _render_rgb_array(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        self._render_human()
        return np.transpose(pygame.surfarray.array3d(self.screen), axes=(1, 0, 2))
    
    def render(self):
        if self.render_mode == "human":
            return self._render_human()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()
    
    def close(self):
        if self.screen:
            pygame.quit()
            self.screen = None

    def _log_episode_metrics(self):
        """Log episode MPC metrics to JSONL file for monitoring"""
        import json
        from pathlib import Path
        
        # Calculate override rate
        mpc_override_rate = (self.episode_mpc_overrides / max(1, self.step_count)) * 100
        mpc_failure_rate = (self.episode_mpc_failures / max(1, self.step_count)) * 100
        avg_slack_magnitude = self.episode_total_slack / max(1, self.step_count)
        
        metrics = {
            'mpc_override_rate': mpc_override_rate,
            'mpc_failure_rate': mpc_failure_rate,
            'avg_slack_magnitude': avg_slack_magnitude,
            'episode_reward': self.episode_reward,
            'success': int(self.episode_success),
            'hit_obstacle': int(hasattr(self, '_last_hit_obstacle') and self._last_hit_obstacle),
            'episode_length': self.step_count,
        }
        
        # Write to mpc_metrics.jsonl in log directory (if specified)
        if self.log_dir:
            log_dir = Path(self.log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            metrics_file = log_dir / "mpc_metrics.jsonl"
        else:
            metrics_file = Path.cwd() / "mpc_metrics.jsonl"
        
        try:
            with open(metrics_file, 'a') as f:
                json.dump(metrics, f)
                f.write('\n')
        except:
            pass  # Silently fail if can't write


# TEST

if __name__ == "__main__":
    print("Testing ParkingPPOEnv...")
    env = ParkingPPOEnv(render_mode="human")  # ✅ Enable pygame visualization
    obs, info = env.reset()
    print(f" Environment initialized: obs shape={obs.shape}, info keys={info.keys()}")
    
    # Run for multiple episodes (30+ seconds of gameplay)
    for episode in range(5):
        obs, info = env.reset()
        print(f"\n🎬 Episode {episode+1}")
        for step in range(300):  # 500 steps × 0.1s = 50 seconds per episode
            action = env.action_space.sample()
            obs, reward, term, trunc, info = env.step(action)
            if term or trunc:
                print(f"Episode ended: success={info.get('is_success', False)}, steps={step+1}")
                break
    
    env.close()
    print("\n✅ Environment test passed!")

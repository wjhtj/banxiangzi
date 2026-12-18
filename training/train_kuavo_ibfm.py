"""GPU Training for Kuavo 4 Pro I-BFM Locomotion + Carry Foundation Policy in IsaacGym.

Learns:
  1. Backward behavior embedding B(s_beh) on S^{63} with FB orthonormality
  2. Forward successor maps F1(s, a, z), F2(s, a, z) via I-BFM Bellman loss
  3. Distilled proprioceptive backward encoder B_obs(s_prop, h, arm_ctx) -> S^{63}
  4. Sphere-log-map Residual MLP Actor + Asymmetric Critic via Clipped PPO
  5. Zero-shot reward inference of canonical skill latents into skill_latents.npz
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

# IsaacGym MUST be imported before PyTorch
from isaacgym import gymapi, gymtorch  # noqa: E402
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from control.ibfm.model import (  # noqa: E402
    ACTION_DIM,
    ACTION_SCALE,
    ARM_CTX_DIM,
    ARM_JOINTS,
    ARM_Q_CARRY,
    ARM_Q_READY,
    ARM_Q_SAFE,
    BEHAVIOR_DIM,
    GAIT_FREQ_HZ,
    HISTORY_LEN,
    KD_LEG,
    KP_LEG,
    LEG_JOINTS,
    LEG_Q_DEFAULT,
    POLICY_DT,
    PRIVILEGED_EXTRA_DIM,
    PROP_DIM,
    STAND_BASE_Z,
    TORQUE_LIMITS_LEG,
    Z_DIM,
    KuavoIBFMModel,
)
from control.ibfm.reward_inference import infer_skill_latents, sample_uniform_behavior_grid  # noqa: E402
from control.ibfm.spherical import project_to_sphere  # noqa: E402


@torch.jit.script
def quat_rotate_inverse_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 3:4]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a - b + c


@torch.jit.script
def quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 3:4]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0
    return a + b + c


class KuavoIBFMGymEnv:
    """Vectorized GPU IsaacGym environment for Kuavo biped_s45 locomotion & carry."""

    def __init__(self, num_envs: int = 1536, sim_device: str = "cuda:0") -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(sim_device)
        self.sim_dt = 0.005
        self.decimation = 4  # 200 Hz physics -> 50 Hz policy
        self.dt = self.sim_dt * self.decimation
        self.max_episode_steps = 1000  # 20 seconds

        self.gym = gymapi.acquire_gym()
        sim_params = gymapi.SimParams()
        sim_params.dt = self.sim_dt
        sim_params.substeps = 1
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        sim_params.use_gpu_pipeline = True
        sim_params.physx.use_gpu = True
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 4
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.contact_offset = 0.01
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.bounce_threshold_velocity = 0.5
        sim_params.physx.max_depenetration_velocity = 1.0
        sim_params.physx.default_buffer_size_multiplier = 5.0
        sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024

        self.sim = self.gym.create_sim(0, 0, gymapi.SIM_PHYSX, sim_params)
        if self.sim is None:
            raise RuntimeError("Failed to create IsaacGym sim")

        # Ground plane
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = 1.0
        plane_params.dynamic_friction = 1.0
        plane_params.restitution = 0.0
        self.gym.add_ground(self.sim, plane_params)

        # Load Kuavo biped_s45_ibfm.urdf
        urdf_dir = str(PROJECT_ROOT / "robots" / "biped_s45" / "urdf")
        opts = gymapi.AssetOptions()
        opts.fix_base_link = False
        opts.default_dof_drive_mode = int(gymapi.DOF_MODE_EFFORT)
        opts.collapse_fixed_joints = True
        opts.replace_cylinder_with_capsule = True
        opts.angular_damping = 0.01
        opts.linear_damping = 0.01
        opts.max_angular_velocity = 50.0
        opts.max_linear_velocity = 50.0

        self.asset = self.gym.load_asset(self.sim, urdf_dir, "biped_s45_ibfm.urdf", opts)
        self.num_dofs = self.gym.get_asset_dof_count(self.asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(self.asset)

        dof_names = self.gym.get_asset_dof_names(self.asset)
        body_names = self.gym.get_asset_rigid_body_names(self.asset)

        self.leg_idx = torch.tensor([dof_names.index(n) for n in LEG_JOINTS], device=self.device, dtype=torch.long)
        self.arm_idx = torch.tensor([dof_names.index(n) for n in ARM_JOINTS], device=self.device, dtype=torch.long)
        self.head_idx = torch.tensor(
            [dof_names.index("zhead_1_joint"), dof_names.index("zhead_2_joint")],
            device=self.device,
            dtype=torch.long,
        )

        self.l_foot_body_idx = body_names.index("leg_l6_link")
        self.r_foot_body_idx = body_names.index("leg_r6_link")
        self.l_hand_body_idx = body_names.index("zarm_l7_link")
        self.r_hand_body_idx = body_names.index("zarm_r7_link")
        self.torso_body_idx = body_names.index("base_link")

        # Configure DOF properties matching MuJoCo kuavo_s45_free.xml
        dof_props = self.gym.get_asset_dof_properties(self.asset)
        dof_props["driveMode"][:] = int(gymapi.DOF_MODE_EFFORT)
        dof_props["stiffness"][:] = 0.0
        dof_props["damping"][:] = 0.1
        dof_props["armature"][:] = 0.05
        dof_props["friction"][:] = 0.02
        for idx in self.arm_idx.cpu().tolist():
            dof_props["damping"][idx] = 0.8
            dof_props["armature"][idx] = 0.08
        for idx in self.head_idx.cpu().tolist():
            dof_props["damping"][idx] = 0.4
            dof_props["armature"][idx] = 0.05

        self.dof_lower = torch.tensor(dof_props["lower"], device=self.device, dtype=torch.float32)
        self.dof_upper = torch.tensor(dof_props["upper"], device=self.device, dtype=torch.float32)
        self.torque_limits_leg = torch.tensor(TORQUE_LIMITS_LEG, device=self.device, dtype=torch.float32)
        self.torque_limits_all = torch.tensor(dof_props["effort"], device=self.device, dtype=torch.float32)

        # Create parallel grid of environments
        spacing = 2.0
        envs_per_row = int(math.sqrt(self.num_envs))
        lower = gymapi.Vec3(-spacing, -spacing, 0.0)
        upper = gymapi.Vec3(spacing, spacing, spacing)

        self.envs = []
        self.actors = []
        base_init_pose = gymapi.Transform()
        base_init_pose.p = gymapi.Vec3(0.0, 0.0, STAND_BASE_Z)
        base_init_pose.r = gymapi.Quat(0.0, 0.0, 0.0, 1.0)

        for i in range(self.num_envs):
            env = self.gym.create_env(self.sim, lower, upper, envs_per_row)
            actor = self.gym.create_actor(env, self.asset, base_init_pose, "kuavo", i, 1)
            self.gym.set_actor_dof_properties(env, actor, dof_props)

            # Randomize foot/body friction [0.65, 1.30]
            shape_props = self.gym.get_actor_rigid_shape_properties(env, actor)
            fric = float(np.random.uniform(0.65, 1.30))
            for sp in shape_props:
                sp.friction = fric
                sp.restitution = 0.0
            self.gym.set_actor_rigid_shape_properties(env, actor, shape_props)

            # Light torso mass perturbation [-1.5, +2.5] kg for robustness
            rb_props = self.gym.get_actor_rigid_body_properties(env, actor)
            rb_props[self.torso_body_idx].mass = max(
                22.0, rb_props[self.torso_body_idx].mass + float(np.random.uniform(-1.5, 2.5))
            )
            self.gym.set_actor_rigid_body_properties(env, actor, rb_props, recomputeInertia=True)

            self.envs.append(env)
            self.actors.append(actor)

        self.gym.prepare_sim(self.sim)

        # Acquire GPU state tensors
        self.root_tensor = gymtorch.wrap_tensor(self.gym.acquire_actor_root_state_tensor(self.sim))
        self.dof_tensor = gymtorch.wrap_tensor(self.gym.acquire_dof_state_tensor(self.sim))
        self.rb_tensor = gymtorch.wrap_tensor(self.gym.acquire_rigid_body_state_tensor(self.sim))
        self.contact_tensor = gymtorch.wrap_tensor(self.gym.acquire_net_contact_force_tensor(self.sim))

        self.root_states = self.root_tensor.view(self.num_envs, 13)
        self.dof_pos = self.dof_tensor.view(self.num_envs, self.num_dofs, 2)[..., 0]
        self.dof_vel = self.dof_tensor.view(self.num_envs, self.num_dofs, 2)[..., 1]
        self.rb_states = self.rb_tensor.view(self.num_envs, self.num_bodies, 13)
        self.contact_forces = self.contact_tensor.view(self.num_envs, self.num_bodies, 3)

        # Reference joint positions and PD gains
        self.leg_q_default = torch.tensor(LEG_Q_DEFAULT, device=self.device, dtype=torch.float32)
        self.arm_q_safe = torch.tensor(ARM_Q_SAFE, device=self.device, dtype=torch.float32)
        self.arm_q_ready = torch.tensor(ARM_Q_READY, device=self.device, dtype=torch.float32)
        self.arm_q_carry = torch.tensor(ARM_Q_CARRY, device=self.device, dtype=torch.float32)
        self.arm_q_chest_brace = torch.tensor(
            [
                0.38, -0.25, -0.43, -2.08, -0.44, 0.24, 0.23,
                0.38,  0.25,  0.43, -2.08,  0.44, -0.24, 0.23,
            ],
            device=self.device,
            dtype=torch.float32,
        )

        self.default_dof_pos = torch.zeros(self.num_dofs, device=self.device, dtype=torch.float32)
        self.default_dof_pos[self.leg_idx] = self.leg_q_default
        self.default_dof_pos[self.arm_idx] = self.arm_q_safe
        self.default_dof_pos[self.head_idx] = torch.tensor([0.0, 0.20], device=self.device)

        self.kp_all = torch.zeros(self.num_dofs, device=self.device, dtype=torch.float32)
        self.kd_all = torch.zeros(self.num_dofs, device=self.device, dtype=torch.float32)
        self.kp_all[self.leg_idx] = torch.tensor(KP_LEG, device=self.device)
        self.kd_all[self.leg_idx] = torch.tensor(KD_LEG, device=self.device)
        kp_arm = torch.tensor([280, 280, 200, 240, 95, 95, 95] * 2, device=self.device, dtype=torch.float32)
        kd_arm = torch.tensor([28, 28, 20, 24, 9.5, 9.5, 9.5] * 2, device=self.device, dtype=torch.float32)
        self.kp_all[self.arm_idx] = kp_arm
        self.kd_all[self.arm_idx] = kd_arm
        self.kp_all[self.head_idx] = torch.tensor([25.0, 45.0], device=self.device)
        self.kd_all[self.head_idx] = torch.tensor([3.5, 5.5], device=self.device)

        self.pd_scale = torch.ones((self.num_envs, self.num_dofs), device=self.device, dtype=torch.float32)
        self.gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(self.num_envs, 1)
        self.sole_offset = torch.tensor([0.015, 0.0, -0.0595], device=self.device).repeat(self.num_envs, 1)

        # Buffers
        self.episode_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.last_action = torch.zeros((self.num_envs, ACTION_DIM), device=self.device, dtype=torch.float32)
        self.history = torch.zeros((self.num_envs, HISTORY_LEN, PROP_DIM), device=self.device, dtype=torch.float32)
        self.prev_lin_vel_b = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

        # Commands & carry state
        self.cmd_vx = torch.zeros(self.num_envs, device=self.device)
        self.cmd_vy = torch.zeros(self.num_envs, device=self.device)
        self.cmd_wz = torch.zeros(self.num_envs, device=self.device)
        self.carrying = torch.zeros(self.num_envs, device=self.device)
        self.wrist_load = torch.zeros(self.num_envs, device=self.device)
        self.wrist_force_3d = torch.zeros((self.num_envs, 3), device=self.device)
        self.arm_target = self.arm_q_safe.unsqueeze(0).repeat(self.num_envs, 1)
        self.arm_target_cur = self.arm_q_safe.unsqueeze(0).repeat(self.num_envs, 1)
        self.cmd_timer = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

        # Gait & air-time tracking
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)
        self.feet_air_time = torch.zeros((self.num_envs, 2), device=self.device)
        self.last_contacts = torch.ones((self.num_envs, 2), device=self.device, dtype=torch.bool)
        self.push_timer = torch.randint(150, 400, (self.num_envs,), device=self.device)

        # External force buffer for simulating carried box payload
        self.ext_forces = torch.zeros((self.num_envs, self.num_bodies, 3), device=self.device, dtype=torch.float32)
        self.torque_tensor = torch.zeros((self.num_envs, self.num_dofs), device=self.device, dtype=torch.float32)

        self.reset_idx(torch.arange(self.num_envs, device=self.device))

    def _sample_commands(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        u = torch.rand(n, device=self.device)

        vx = torch.zeros(n, device=self.device)
        vy = torch.zeros(n, device=self.device)
        wz = torch.zeros(n, device=self.device)
        carry = torch.zeros(n, device=self.device)

        # Mode distribution (enriched FALCON carry turns/bwd + smooth arm transitions):
        #   0.00 - 0.14: pure stand (no carry)
        #   0.14 - 0.34: forward walk
        #   0.34 - 0.46: backward walk
        #   0.46 - 0.62: turn-in-place or strafe
        #   0.62 - 0.70: carry stand
        #   0.70 - 0.80: pure carry turn-in-place (critical for corridor 90 deg turns)
        #   0.80 - 0.88: carry backward walk (critical for rack/workbench retreat)
        #   0.88 - 1.00: carry forward walk + gentle steering
        m_fwd = (u >= 0.14) & (u < 0.34)
        m_bwd = (u >= 0.34) & (u < 0.46)
        m_turn = (u >= 0.46) & (u < 0.62)
        m_cstand = (u >= 0.62) & (u < 0.70)
        m_cturn = (u >= 0.70) & (u < 0.80)
        m_cbwd = (u >= 0.80) & (u < 0.88)
        m_cfwd = u >= 0.88

        # Forward walk
        vx[m_fwd] = torch.empty(int(m_fwd.sum()), device=self.device).uniform_(0.18, 0.58)
        # Backward walk
        vx[m_bwd] = torch.empty(int(m_bwd.sum()), device=self.device).uniform_(-0.36, -0.15)
        # Turn in place / strafe
        sub = torch.rand(int(m_turn.sum()), device=self.device)
        wz_t = torch.empty(int(m_turn.sum()), device=self.device).uniform_(-0.80, 0.80)
        vy_t = torch.empty(int(m_turn.sum()), device=self.device).uniform_(-0.24, 0.24)
        wz[m_turn] = torch.where(sub < 0.72, wz_t, torch.zeros_like(wz_t))
        vy[m_turn] = torch.where(sub >= 0.72, vy_t, torch.zeros_like(vy_t))
        # Carry stand
        carry[m_cstand] = 1.0
        # Pure carry turn
        carry[m_cturn] = 1.0
        sign_ct = torch.where(torch.rand(int(m_cturn.sum()), device=self.device) < 0.5, -1.0, 1.0)
        wz[m_cturn] = sign_ct * torch.empty(int(m_cturn.sum()), device=self.device).uniform_(0.18, 0.60)
        # Carry walk backward
        carry[m_cbwd] = 1.0
        vx[m_cbwd] = torch.empty(int(m_cbwd.sum()), device=self.device).uniform_(-0.32, -0.15)
        # Carry walk forward + gentle steering
        carry[m_cfwd] = 1.0
        vx[m_cfwd] = torch.empty(int(m_cfwd.sum()), device=self.device).uniform_(0.15, 0.40)
        wz[m_cfwd] = torch.empty(int(m_cfwd.sum()), device=self.device).uniform_(-0.35, 0.35)

        self.cmd_vx[env_ids] = vx
        self.cmd_vy[env_ids] = vy
        self.cmd_wz[env_ids] = wz
        self.carrying[env_ids] = carry
        self.cmd_timer[env_ids] = torch.randint(150, 300, (n,), device=self.device)

        # FALCON-style 3D wrist force curriculum: vertical heavy payload (0.8..4.4 kg) + horizontal dynamic inertia
        fz_down = torch.where(
            carry > 0.5,
            torch.empty(n, device=self.device).uniform_(4.0, 22.0),  # 0.8..4.4 kg total
            torch.zeros(n, device=self.device),
        )
        fx_dyn = torch.where(
            carry > 0.5,
            torch.empty(n, device=self.device).uniform_(-5.5, 5.5),
            torch.zeros(n, device=self.device),
        )
        fy_dyn = torch.where(
            carry > 0.5,
            torch.empty(n, device=self.device).uniform_(-5.5, 5.5),
            torch.zeros(n, device=self.device),
        )
        self.wrist_force_3d[env_ids, 0] = fx_dyn
        self.wrist_force_3d[env_ids, 1] = fy_dyn
        self.wrist_force_3d[env_ids, 2] = -fz_down
        self.wrist_load[env_ids] = fz_down

        # Continuous arm posture curriculum (covers SAFE <-> READY <-> CARRY <-> CHEST_BRACE transitions)
        noise_arm = torch.empty((n, 14), device=self.device).uniform_(-0.09, 0.09)
        u_arm = torch.rand(n, device=self.device)
        free_ref = torch.where(
            (u_arm < 0.35).unsqueeze(-1),
            self.arm_q_ready.unsqueeze(0).expand(n, -1),
            torch.where(
                (u_arm < 0.45).unsqueeze(-1),
                0.5 * (self.arm_q_safe + self.arm_q_ready).unsqueeze(0).expand(n, -1),
                self.arm_q_safe.unsqueeze(0).expand(n, -1),
            ),
        )
        carry_ref = torch.where(
            (u_arm < 0.20).unsqueeze(-1),
            self.arm_q_ready.unsqueeze(0).expand(n, -1),
            torch.where(
                (u_arm < 0.55).unsqueeze(-1),
                self.arm_q_chest_brace.unsqueeze(0).expand(n, -1),
                self.arm_q_carry.unsqueeze(0).expand(n, -1),
            ),
        )
        arm_ref = torch.where((carry > 0.5).unsqueeze(-1), carry_ref, free_ref)
        self.arm_target[env_ids] = arm_ref + noise_arm

    def reset_idx(self, env_ids: torch.Tensor) -> None:
        n = int(env_ids.numel())
        if n == 0:
            return
        self.root_states[env_ids] = 0.0
        self.root_states[env_ids, 2] = STAND_BASE_Z + 0.005
        # Random yaw
        yaws = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        self.root_states[env_ids, 5] = torch.sin(0.5 * yaws)
        self.root_states[env_ids, 6] = torch.cos(0.5 * yaws)

        init_dof = self.default_dof_pos.unsqueeze(0).repeat(n, 1)
        init_dof[:, self.leg_idx] += torch.empty((n, 12), device=self.device).uniform_(-0.03, 0.03)
        self.dof_pos[env_ids] = init_dof
        self.dof_vel[env_ids] = 0.0

        ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.root_tensor), gymtorch.unwrap_tensor(ids_int32), n
        )
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self.dof_tensor), gymtorch.unwrap_tensor(ids_int32), n
        )

        self.pd_scale[env_ids] = torch.empty((n, self.num_dofs), device=self.device).uniform_(0.90, 1.10)
        self.episode_step[env_ids] = 0
        self.last_action[env_ids] = 0.0
        self.history[env_ids] = 0.0
        self.prev_lin_vel_b[env_ids] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.last_contacts[env_ids] = True
        self._sample_commands(env_ids)
        self.arm_target_cur[env_ids] = self.arm_target[env_ids].clone()
        is_moving = (torch.sqrt(self.cmd_vx[env_ids] ** 2 + self.cmd_vy[env_ids] ** 2) > 0.05) | (self.cmd_wz[env_ids].abs() > 0.07)
        self.gait_phase[env_ids] = torch.where(is_moving, torch.rand(n, device=self.device), torch.zeros(n, device=self.device))

    def get_behavior_state(self) -> torch.Tensor:
        """Exact 7D behavior vector s_beh matching control/ibfm/reward_inference.py."""
        q = self.root_states[:, 3:7]
        lin_vel_b = quat_rotate_inverse_xyzw(q, self.root_states[:, 7:10])
        ang_vel_b = quat_rotate_inverse_xyzw(q, self.root_states[:, 10:13])
        proj_grav = quat_rotate_inverse_xyzw(q, self.gravity_vec)
        pelvis_z = self.root_states[:, 2]
        upright = -proj_grav[:, 2]
        return torch.stack(
            [
                lin_vel_b[:, 0],
                lin_vel_b[:, 1],
                lin_vel_b[:, 2],
                ang_vel_b[:, 2],
                pelvis_z - STAND_BASE_Z,
                upright - 1.0,
                self.carrying,
            ],
            dim=-1,
        )

    def get_command_behavior(self) -> torch.Tensor:
        """Target behavior vector s_beh corresponding to current commands."""
        z = torch.zeros((self.num_envs, BEHAVIOR_DIM), device=self.device, dtype=torch.float32)
        z[:, 0] = self.cmd_vx
        z[:, 1] = self.cmd_vy
        z[:, 3] = self.cmd_wz
        z[:, 6] = self.carrying
        return z

    def get_observations(self, noisy: bool = True) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q = self.root_states[:, 3:7]
        lin_vel_b = quat_rotate_inverse_xyzw(q, self.root_states[:, 7:10])
        ang_vel_b = quat_rotate_inverse_xyzw(q, self.root_states[:, 10:13])
        proj_grav = quat_rotate_inverse_xyzw(q, self.gravity_vec)

        q_leg = self.dof_pos[:, self.leg_idx]
        dq_leg = self.dof_vel[:, self.leg_idx]
        q_arm = self.dof_pos[:, self.arm_idx]

        if noisy:
            ang_vel_b = ang_vel_b + torch.randn_like(ang_vel_b) * 0.04
            proj_grav = proj_grav + torch.randn_like(proj_grav) * 0.015
            q_leg = q_leg + torch.randn_like(q_leg) * 0.008
            dq_leg = dq_leg + torch.randn_like(dq_leg) * 0.10

        gait_sc = torch.stack(
            [
                torch.sin(2.0 * math.pi * self.gait_phase),
                torch.cos(2.0 * math.pi * self.gait_phase),
            ],
            dim=-1,
        )

        s_prop = torch.cat(
            [
                ang_vel_b * 0.25,
                proj_grav,
                q_leg - self.leg_q_default.unsqueeze(0),
                dq_leg * 0.05,
                self.last_action,
                gait_sc,
            ],
            dim=-1,
        )

        arm_ctx = torch.cat(
            [
                q_arm - self.arm_q_safe.unsqueeze(0),
                self.carrying.unsqueeze(-1),
            ],
            dim=-1,
        )

        l_c = (self.contact_forces[:, self.l_foot_body_idx, 2] > 15.0).float()
        r_c = (self.contact_forces[:, self.r_foot_body_idx, 2] > 15.0).float()
        priv_extra = torch.stack(
            [
                lin_vel_b[:, 0],
                lin_vel_b[:, 1],
                lin_vel_b[:, 2],
                self.root_states[:, 2] - STAND_BASE_Z,
                l_c,
                r_c,
                self.wrist_load / 12.0,
            ],
            dim=-1,
        )

        return s_prop, self.history.reshape(self.num_envs, -1), arm_ctx, priv_extra

    def step(
        self, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_clamped = action.clamp(-4.0, 4.0)
        q_leg_des = self.leg_q_default.unsqueeze(0) + ACTION_SCALE * action_clamped

        # Smoothly slew current arm target (trains READY <-> SAFE <-> CARRY transitions smoothly)
        arm_diff = (self.arm_target - self.arm_target_cur).clamp(-2.2 * self.dt, 2.2 * self.dt)
        self.arm_target_cur = self.arm_target_cur + arm_diff

        # Target DOFs for legs, arms, head
        target_dof = self.default_dof_pos.unsqueeze(0).repeat(self.num_envs, 1)
        target_dof[:, self.leg_idx] = q_leg_des
        target_dof[:, self.arm_idx] = self.arm_target_cur

        # Periodic light velocity perturbations so recovery stays robust
        self.push_timer -= 1
        push_envs = (self.push_timer <= 0).nonzero(as_tuple=False).squeeze(-1)
        if push_envs.numel() > 0:
            self.root_states[push_envs, 7] += torch.empty(push_envs.numel(), device=self.device).uniform_(-0.15, 0.15)
            self.root_states[push_envs, 8] += torch.empty(push_envs.numel(), device=self.device).uniform_(-0.15, 0.15)
            self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_tensor))
            self.push_timer[push_envs] = torch.randint(250, 450, (push_envs.numel(),), device=self.device)

        # FALCON 3D box payload + inertial reaction forces on hands when carrying
        self.ext_forces.zero_()
        f_jitter = torch.empty((self.num_envs, 3), device=self.device).uniform_(-1.2, 1.2) * self.carrying.unsqueeze(-1)
        f_hand = self.wrist_force_3d + f_jitter
        self.ext_forces[:, self.l_hand_body_idx, :] = f_hand
        self.ext_forces[:, self.r_hand_body_idx, :] = f_hand

        # 4 physics substeps (200 Hz)
        for _ in range(self.decimation):
            self.gym.refresh_dof_state_tensor(self.sim)
            kp = self.kp_all.unsqueeze(0) * self.pd_scale
            kd = self.kd_all.unsqueeze(0) * torch.sqrt(self.pd_scale)
            tau = kp * (target_dof - self.dof_pos) - kd * self.dof_vel
            tau = torch.clamp(tau, -self.torque_limits_all.unsqueeze(0), self.torque_limits_all.unsqueeze(0))
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(tau))
            self.gym.apply_rigid_body_force_tensors(
                self.sim,
                gymtorch.unwrap_tensor(self.ext_forces),
                None,
                gymapi.ENV_SPACE,
            )
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)

        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.episode_step += 1
        self.cmd_timer -= 1

        cmd_speed = torch.sqrt(self.cmd_vx ** 2 + self.cmd_vy ** 2)
        is_moving = (cmd_speed > 0.05) | (self.cmd_wz.abs() > 0.07)
        self.gait_phase = torch.where(
            is_moving,
            (self.gait_phase + self.dt * GAIT_FREQ_HZ) % 1.0,
            torch.zeros_like(self.gait_phase),
        )

        # Compute rewards & terminations using updated observable gait_phase
        rew, done = self._compute_reward_and_done(action_clamped)
        lin_vel_now = quat_rotate_inverse_xyzw(self.root_states[:, 3:7], self.root_states[:, 7:10])
        self.prev_lin_vel_b = lin_vel_now[:, :2].detach().clone()

        # Capture current s_prop BEFORE overwriting history and resetting done envs
        s_prop_cur, _, arm_ctx_cur, _ = self.get_observations(noisy=True)
        # Update rolling history cleanly
        self.history = torch.cat([self.history[:, 1:, :], s_prop_cur.unsqueeze(1)], dim=1)
        self.last_action = action_clamped.detach()

        next_s_beh = self.get_behavior_state()

        # Re-sample commands on timer expiration
        cmd_exp = (self.cmd_timer <= 0) & (~done)
        if cmd_exp.any():
            self._sample_commands(cmd_exp.nonzero(as_tuple=False).squeeze(-1))

        # Reset terminated envs AFTER capturing next_s_beh
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self.reset_idx(done_ids)

        s_prop, hist, arm_ctx, priv_extra = self.get_observations(noisy=True)
        return s_prop, hist, arm_ctx, priv_extra, rew, done, next_s_beh

    def _compute_reward_and_done(self, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.root_states[:, 3:7]
        lin_vel_b = quat_rotate_inverse_xyzw(q, self.root_states[:, 7:10])
        ang_vel_b = quat_rotate_inverse_xyzw(q, self.root_states[:, 10:13])
        proj_grav = quat_rotate_inverse_xyzw(q, self.gravity_vec)
        pelvis_z = self.root_states[:, 2]

        cmd_speed = torch.sqrt(self.cmd_vx ** 2 + self.cmd_vy ** 2)
        is_moving = (cmd_speed > 0.05) | (self.cmd_wz.abs() > 0.07)
        sin_phase = torch.sin(2.0 * math.pi * self.gait_phase)

        # Foot positions & velocities (at sole center)
        l_pos = self.rb_states[:, self.l_foot_body_idx, :3] + quat_rotate_xyzw(
            self.rb_states[:, self.l_foot_body_idx, 3:7], self.sole_offset
        )
        r_pos = self.rb_states[:, self.r_foot_body_idx, :3] + quat_rotate_xyzw(
            self.rb_states[:, self.r_foot_body_idx, 3:7], self.sole_offset
        )
        l_vel_xy = self.rb_states[:, self.l_foot_body_idx, 7:9]
        r_vel_xy = self.rb_states[:, self.r_foot_body_idx, 7:9]

        l_fz = self.contact_forces[:, self.l_foot_body_idx, 2]
        r_fz = self.contact_forces[:, self.r_foot_body_idx, 2]
        l_contact = l_fz > 15.0
        r_contact = r_fz > 15.0
        contacts = torch.stack([l_contact, r_contact], dim=-1)

        # Air-time tracking (rewards crisp touchdowns after ~0.25-0.40s swing)
        first_contact = (self.feet_air_time > 0.0) & contacts
        self.feet_air_time += self.dt
        rew_air_time = torch.sum((self.feet_air_time - 0.24).clamp(min=-0.15, max=0.25) * first_contact.float(), dim=-1)
        self.feet_air_time = torch.where(contacts, torch.zeros_like(self.feet_air_time), self.feet_air_time)

        # Observable oscillator-guided alternating stepping rewards (wide +/-0.22 DSP overlap eliminates hopping/staggering)
        l_want_stance = sin_phase >= -0.22
        r_want_stance = sin_phase <= 0.22
        rew_phase_contact = 1.0 * ((l_contact == l_want_stance).float() + (r_contact == r_want_stance).float())

        l_swing_tgt = (-sin_phase).clamp(min=0.0) * 0.085
        r_swing_tgt = (sin_phase).clamp(min=0.0) * 0.085
        rew_swing_h = 0.9 * (
            ((~l_want_stance).float() * torch.exp(-((l_pos[:, 2] - l_swing_tgt) ** 2) / 0.0015))
            + ((~r_want_stance).float() * torch.exp(-((r_pos[:, 2] - r_swing_tgt) ** 2) / 0.0015))
        )
        q_leg = self.dof_pos[:, self.leg_idx]
        rew_knee_lift = 0.35 * (
            ((~l_want_stance).float() * (q_leg[:, 3] - 0.52).clamp(0.0, 0.45))
            + ((~r_want_stance).float() * (q_leg[:, 9] - 0.52).clamp(0.0, 0.45))
        )

        # Anti-skating stance slip penalty (focused strictly on flat-foot horizontal slide)
        slip_l = l_contact.float() * torch.norm(l_vel_xy, dim=-1)
        slip_r = r_contact.float() * torch.norm(r_vel_xy, dim=-1)
        rew_no_slip = -0.35 * (slip_l + slip_r)

        # Keep feet level (flat ankle pitch/roll when in stance)
        l_grav = quat_rotate_inverse_xyzw(self.rb_states[:, self.l_foot_body_idx, 3:7], self.gravity_vec)
        r_grav = quat_rotate_inverse_xyzw(self.rb_states[:, self.r_foot_body_idx, 3:7], self.gravity_vec)
        rew_flat_feet = -0.60 * (
            l_contact.float() * torch.sum(l_grav[:, :2] ** 2, dim=-1)
            + r_contact.float() * torch.sum(r_grav[:, :2] ** 2, dim=-1)
        )

        # Foot lateral separation in body frame (prevent crossing legs / scissoring)
        l_rel_b = quat_rotate_inverse_xyzw(q, l_pos - self.root_states[:, :3])
        r_rel_b = quat_rotate_inverse_xyzw(q, r_pos - self.root_states[:, :3])
        foot_width = l_rel_b[:, 1] - r_rel_b[:, 1]
        rew_feet_width = -1.5 * (foot_width - 0.174).clamp(max=0.0) ** 2 - 0.4 * (foot_width - 0.174) ** 2

        # Velocity tracking + directional progress + break v=0 local optimum when moving
        err_xy = (lin_vel_b[:, 0] - self.cmd_vx) ** 2 + (lin_vel_b[:, 1] - self.cmd_vy) ** 2
        err_wz = (ang_vel_b[:, 2] - self.cmd_wz) ** 2
        rew_track_xy = 3.5 * torch.exp(-err_xy / 0.08)
        rew_track_wz = 2.6 * torch.exp(-err_wz / 0.08)
        rew_prog = 2.2 * is_moving.float() * torch.clamp(
            lin_vel_b[:, 0] * self.cmd_vx + lin_vel_b[:, 1] * self.cmd_vy + 0.4 * ang_vel_b[:, 2] * self.cmd_wz,
            min=-0.2,
            max=0.5,
        )
        rew_anti_freeze = -2.2 * is_moving.float() * torch.exp(
            -(lin_vel_b[:, 0] ** 2 + lin_vel_b[:, 1] ** 2 + 0.25 * (ang_vel_b[:, 2] ** 2)) / 0.015
        )

        # Stand-still anchor reward (strong double-support calm stand)
        stand_score = (
            1.6 * torch.exp(-(lin_vel_b[:, 0] ** 2 + lin_vel_b[:, 1] ** 2) / 0.012 - (ang_vel_b[:, 2] ** 2) / 0.02)
            + 0.7 * (l_contact & r_contact).float()
            - 0.6 * torch.sum((q_leg - self.leg_q_default.unsqueeze(0)) ** 2, dim=-1)
            - 0.8 * (torch.norm(l_vel_xy, dim=-1) + torch.norm(r_vel_xy, dim=-1))
        )
        move_score = rew_phase_contact + rew_swing_h + rew_knee_lift + 1.4 * rew_air_time + rew_prog + rew_anti_freeze

        # Orientation, height, smoothness & anti-stagger penalties (smooth fore-aft CoM velocity & zero reversal)
        rew_upright = -(4.5 + 1.4 * self.carrying) * torch.sum(proj_grav[:, :2] ** 2, dim=-1)
        rew_height = -10.0 * (pelvis_z - STAND_BASE_Z) ** 2
        rew_vz = -0.8 * (lin_vel_b[:, 2] ** 2)
        rew_vel_smooth = -2.0 * torch.sum((lin_vel_b[:, :2] - self.prev_lin_vel_b) ** 2, dim=-1)
        rew_no_rev = -2.5 * (
            ((self.cmd_vx > 0.10) & (lin_vel_b[:, 0] < 0.0)).float() * (-lin_vel_b[:, 0])
            + ((self.cmd_vx < -0.10) & (lin_vel_b[:, 0] > 0.0)).float() * lin_vel_b[:, 0]
        )
        rew_ang_xy = -0.45 * torch.sum(ang_vel_b[:, :2] ** 2, dim=-1)
        rew_act_rate = -0.07 * torch.sum((action - self.last_action) ** 2, dim=-1)
        rew_hip_reg = -0.25 * (q_leg[:, 0] ** 2 + q_leg[:, 6] ** 2 + q_leg[:, 1] ** 2 + q_leg[:, 7] ** 2)
        rew_alive = 0.20

        total_rew = (
            rew_track_xy
            + rew_track_wz
            + torch.where(is_moving, move_score, stand_score)
            + rew_no_slip
            + rew_flat_feet
            + rew_feet_width
            + rew_upright
            + rew_height
            + rew_vz
            + rew_vel_smooth
            + rew_no_rev
            + rew_ang_xy
            + rew_act_rate
            + rew_hip_reg
            + rew_alive
        ) * self.dt * 5.0  # clean scale ~ [0, 0.5] per step

        # Termination
        fallen = (pelvis_z < 0.56) | (proj_grav[:, 2] > -0.55) | torch.isnan(pelvis_z)
        timeout = self.episode_step >= self.max_episode_steps
        done = fallen | timeout

        # Strong fall penalty so value estimates distinguish falling clearly
        total_rew = torch.where(fallen, total_rew - 5.0, total_rew)
        return total_rew, done


def fb_bellman_loss(
    model: KuavoIBFMModel,
    target_backward: nn.Module,
    target_f1: nn.Module,
    target_f2: nn.Module,
    s_prop: torch.Tensor,
    hist: torch.Tensor,
    arm_ctx: torch.Tensor,
    action: torch.Tensor,
    z: torch.Tensor,
    next_s_prop: torch.Tensor,
    next_hist: torch.Tensor,
    next_arm_ctx: torch.Tensor,
    next_s_beh: torch.Tensor,
    done: torch.Tensor,
    gamma: float = 0.98,
    ortho_coef: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """I-BFM Forward-Backward representation + orthonormality loss."""
    b_embed = model.backward_map(next_s_beh)  # (N, Z_DIM)
    f1, f2 = model.forward_maps(s_prop, hist, arm_ctx, action, z)

    with torch.no_grad():
        next_b_obs = model.obs_backward_map(next_s_prop, next_hist, next_arm_ctx)
        next_act = model.actor_mean(next_s_prop, next_hist, next_arm_ctx, z, detach_b_obs=True)
        norm_p, norm_h = model.normalize_prop_and_history(next_s_prop, next_hist)
        z_unit = z / math.sqrt(float(model.z_dim))
        next_feat = torch.cat([norm_p, norm_h, next_arm_ctx, next_act, z_unit], dim=-1)
        tf1 = target_f1(next_feat)
        tf2 = target_f2(next_feat)

        next_b_target = project_to_sphere(target_backward(next_s_beh))
        not_done = (~done).float().unsqueeze(-1)
        m1_next = tf1 @ next_b_target.T  # (N, N)
        m2_next = tf2 @ next_b_target.T
        m_next = torch.minimum(m1_next, m2_next) * gamma * not_done

    # Predicted M(s, a, s'_j, z) = F(s, a, z) @ B(s'_j)^T
    m1 = f1 @ b_embed.T
    m2 = f2 @ b_embed.T

    n = b_embed.shape[0]
    eye = torch.eye(n, device=b_embed.device)
    off_diag = 1.0 - eye

    # Off-diagonal Bellman consistency + diagonal successor density
    fb_diag = -((m1.diag() + m2.diag()) * 0.5).mean()
    fb_off = 0.5 * (
        ((m1 - m_next) ** 2 * off_diag).sum() + ((m2 - m_next) ** 2 * off_diag).sum()
    ) / off_diag.sum().clamp_min(1.0)
    fb_loss = fb_diag + fb_off

    # Hyperspherical orthonormality: Cov(B) -> I
    cov = (b_embed.T @ b_embed) / float(n)
    target_cov = torch.eye(model.z_dim, device=b_embed.device)
    ortho_loss = ortho_coef * F.mse_loss(cov, target_cov)

    # Bijective behavior reconstruction loss prevents representation collapse on S^{z_dim-1}
    recon_loss = 0.5 * F.mse_loss(model.beh_decoder(b_embed), next_s_beh * model.beh_scale)

    # Distill proprioceptive B_obs against B(s_beh) so deployment needs no mocap
    b_obs = model.obs_backward_map(next_s_prop, next_hist, next_arm_ctx)
    cos_sim = F.cosine_similarity(b_obs, b_embed.detach(), dim=-1)
    distill_loss = (1.0 - cos_sim).mean()

    return fb_loss + ortho_loss + recon_loss, distill_loss, float(fb_off.item()), float(cos_sim.mean().item())


def pretrain_backward_map(model: KuavoIBFMModel, device: torch.device) -> None:
    """Bijectively pre-train B(s_beh) on dense behavior grid so skill latents start cleanly separated."""
    grid = sample_uniform_behavior_grid(60000, seed=42).to(device)
    opt = torch.optim.Adam(list(model.backward_net.parameters()) + list(model.beh_decoder.parameters()), lr=1e-3)
    target_cov = torch.eye(model.z_dim, device=device)
    model.train()
    for step in range(300):
        idx = torch.randint(0, grid.shape[0], (2048,), device=device)
        sb = grid[idx]
        b = model.backward_map(sb)
        recon = F.mse_loss(model.beh_decoder(b), sb * model.beh_scale)
        cov = (b.T @ b) / 2048.0
        ortho = 2.0 * F.mse_loss(cov, target_cov)
        opt.zero_grad(set_to_none=True)
        (recon + ortho).backward()
        opt.step()
    with torch.no_grad():
        probe = model.backward_map(
            torch.tensor([[0.0, 0, 0, 0, 0, 0, 0], [0.45, 0, 0, 0, 0, 0, 0], [0.0, 0, 0, 0.65, 0, 0, 0]], device=device)
        )
        c_sw = float(F.cosine_similarity(probe[0:1], probe[1:2]).item())
        c_st = float(F.cosine_similarity(probe[0:1], probe[2:3]).item())
    print(f"[Pretrain B(s_beh)] 300 steps done | sw_cos={c_sw:+.3f} | st_cos={c_st:+.3f}", flush=True)


def soft_update(src: nn.Module, dst: nn.Module, tau: float = 0.02) -> None:
    with torch.no_grad():
        for ps, pd in zip(src.parameters(), dst.parameters()):
            pd.data.mul_(1.0 - tau).add_(tau * ps.data)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = KuavoIBFMGymEnv(num_envs=args.num_envs, sim_device=str(device))
    model = KuavoIBFMModel().to(device)

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        print(f"Resumed checkpoint from {args.resume}", flush=True)
    else:
        pretrain_backward_map(model, device)

    # Target networks for FB Bellman updates
    import copy
    target_backward = copy.deepcopy(model.backward_net).eval().requires_grad_(False)
    target_f1 = copy.deepcopy(model.forward_1).eval().requires_grad_(False)
    target_f2 = copy.deepcopy(model.forward_2).eval().requires_grad_(False)

    ppo_params = (
        list(model.actor_in.parameters())
        + list(model.actor_blocks.parameters())
        + list(model.actor_out.parameters())
        + [model.log_std]
        + list(model.critic_net.parameters())
    )
    fb_params = (
        list(model.backward_net.parameters())
        + list(model.beh_decoder.parameters())
        + list(model.forward_1.parameters())
        + list(model.forward_2.parameters())
        + list(model.obs_backward_net.parameters())
    )
    lr_ppo = 1.5e-4 if (args.resume and Path(args.resume).exists()) else 3e-4
    ppo_opt = torch.optim.Adam(ppo_params, lr=lr_ppo, eps=1e-5)
    fb_opt = torch.optim.Adam(fb_params, lr=1e-4, eps=1e-5)
    fb_sched = torch.optim.lr_scheduler.CosineAnnealingLR(fb_opt, T_max=max(1, args.iters), eta_min=1e-5)

    steps_per_iter = args.rollout_steps
    num_envs = args.num_envs

    # Pre-allocate rollout tensors on GPU
    buf_s_prop = torch.zeros((steps_per_iter, num_envs, PROP_DIM), device=device)
    buf_hist = torch.zeros((steps_per_iter, num_envs, HISTORY_LEN * PROP_DIM), device=device)
    buf_arm = torch.zeros((steps_per_iter, num_envs, ARM_CTX_DIM), device=device)
    buf_priv = torch.zeros((steps_per_iter, num_envs, PRIVILEGED_EXTRA_DIM), device=device)
    buf_z = torch.zeros((steps_per_iter, num_envs, Z_DIM), device=device)
    buf_act = torch.zeros((steps_per_iter, num_envs, ACTION_DIM), device=device)
    buf_logp = torch.zeros((steps_per_iter, num_envs), device=device)
    buf_val = torch.zeros((steps_per_iter, num_envs), device=device)
    buf_rew = torch.zeros((steps_per_iter, num_envs), device=device)
    buf_done = torch.zeros((steps_per_iter, num_envs), device=device, dtype=torch.bool)
    buf_next_s_beh = torch.zeros((steps_per_iter, num_envs, BEHAVIOR_DIM), device=device)
    buf_cmd_beh = torch.zeros((steps_per_iter, num_envs, BEHAVIOR_DIM), device=device)
    buf_next_s_prop = torch.zeros((steps_per_iter, num_envs, PROP_DIM), device=device)
    buf_next_hist = torch.zeros((steps_per_iter, num_envs, HISTORY_LEN * PROP_DIM), device=device)
    buf_next_arm = torch.zeros((steps_per_iter, num_envs, ARM_CTX_DIM), device=device)

    ckpt_dir = PROJECT_ROOT / "checkpoints" / "kuavo_ibfm"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    s_prop, hist, arm_ctx, priv_extra = env.get_observations(noisy=True)
    best_rew = -1e9
    total_steps = 0
    t0 = time.time()

    beh_sample_ring = []

    for it in range(1, args.iters + 1):
        model.eval()
        ep_falls = 0
        with torch.no_grad():
            for t in range(steps_per_iter):
                model.prop_norm.update(s_prop)
                s_beh_cmd = env.get_command_behavior()
                buf_cmd_beh[t] = s_beh_cmd
                z_cmd = model.backward_map(s_beh_cmd)

                mean = model.actor_mean(s_prop, hist, arm_ctx, z_cmd, detach_b_obs=True)
                std = model.log_std.clamp(-2.6, 0.3).exp().expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(-1)
                val = model.critic_value(s_prop, hist, arm_ctx, priv_extra, z_cmd)

                next_sp, next_h, next_ac, next_pe, rew, done, next_s_beh = env.step(act)

                buf_s_prop[t] = s_prop
                buf_hist[t] = hist
                buf_arm[t] = arm_ctx
                buf_priv[t] = priv_extra
                buf_z[t] = z_cmd
                buf_act[t] = act
                buf_logp[t] = logp
                buf_val[t] = val
                buf_rew[t] = rew
                buf_done[t] = done
                buf_next_s_beh[t] = next_s_beh
                buf_next_s_prop[t] = next_sp
                buf_next_hist[t] = next_h
                buf_next_arm[t] = next_ac

                ep_falls += int(done.sum().item())
                s_prop, hist, arm_ctx, priv_extra = next_sp, next_h, next_ac, next_pe

            # Bootstrap value & compute GAE
            z_last = model.backward_map(env.get_command_behavior())
            last_val = model.critic_value(s_prop, hist, arm_ctx, priv_extra, z_last)

            adv = torch.zeros((steps_per_iter, num_envs), device=device)
            gae = torch.zeros(num_envs, device=device)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(steps_per_iter)):
                next_v = last_val if t == steps_per_iter - 1 else buf_val[t + 1]
                not_done = (~buf_done[t]).float()
                delta = buf_rew[t] + gamma * next_v * not_done - buf_val[t]
                gae = delta + gamma * lam * not_done * gae
                adv[t] = gae
            ret = adv + buf_val
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        total_steps += steps_per_iter * num_envs
        # Record behavior samples for zero-shot reward inference
        if it > max(10, args.iters - 30):
            beh_sample_ring.append(buf_next_s_beh[::4, ::8].reshape(-1, BEHAVIOR_DIM).cpu())

        # Flatten batch
        B = steps_per_iter * num_envs
        b_sp = buf_s_prop.reshape(B, -1)
        b_h = buf_hist.reshape(B, -1)
        b_ac = buf_arm.reshape(B, -1)
        b_pe = buf_priv.reshape(B, -1)
        b_z = buf_z.reshape(B, -1)
        b_act = buf_act.reshape(B, -1)
        b_logp = buf_logp.reshape(B)
        b_ret = ret.reshape(B)
        b_adv = adv_norm.reshape(B)
        b_nsb = buf_next_s_beh.reshape(B, -1)
        b_nsp = buf_next_s_prop.reshape(B, -1)
        b_nh = buf_next_hist.reshape(B, -1)
        b_nac = buf_next_arm.reshape(B, -1)
        b_done = buf_done.reshape(B)

        # PPO + I-BFM updates
        model.train()
        mb_size = min(8192, B // 3)
        p_loss_acc = 0.0
        v_loss_acc = 0.0
        fb_err_acc = 0.0
        cos_acc = 0.0
        n_updates = 0

        for epoch in range(3):
            perm = torch.randperm(B, device=device)
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                if idx.numel() < 512:
                    continue
                mean = model.actor_mean(b_sp[idx], b_h[idx], b_ac[idx], b_z[idx], detach_b_obs=True)
                std = model.log_std.clamp(-2.6, 0.3).exp().expand_as(mean)
                dist = torch.distributions.Normal(mean, std)
                new_logp = dist.log_prob(b_act[idx]).sum(-1)
                ratio = (new_logp - b_logp[idx]).exp()
                surr1 = ratio * b_adv[idx]
                surr2 = ratio.clamp(0.8, 1.2) * b_adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -0.0012 * dist.entropy().sum(-1).mean()

                val_pred = model.critic_value(b_sp[idx], b_h[idx], b_ac[idx], b_pe[idx], b_z[idx])
                value_loss = 0.5 * F.mse_loss(val_pred, b_ret[idx])

                loss = policy_loss + value_loss + entropy_loss
                ppo_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ppo_params, 1.0)
                ppo_opt.step()

                p_loss_acc += float(policy_loss.item())
                v_loss_acc += float(value_loss.item())
                n_updates += 1

            # 3 FB updates per epoch (9 per iter) so hyperspherical representation separates behaviors cleanly
            for fb_sub in range(3):
                fb_idx = perm[fb_sub * 1024 : (fb_sub + 1) * 1024]
                if fb_idx.numel() < 512:
                    continue
                fb_loss, dist_loss, fb_off, b_cos = fb_bellman_loss(
                    model,
                    target_backward,
                    target_f1,
                    target_f2,
                    b_sp[fb_idx],
                    b_h[fb_idx],
                    b_ac[fb_idx],
                    b_act[fb_idx],
                    b_z[fb_idx],
                    b_nsp[fb_idx],
                    b_nh[fb_idx],
                    b_nac[fb_idx],
                    b_nsb[fb_idx],
                    b_done[fb_idx],
                )
                fb_opt.zero_grad(set_to_none=True)
                (fb_loss + dist_loss).backward()
                nn.utils.clip_grad_norm_(fb_params, 1.0)
                fb_opt.step()

                soft_update(model.backward_net, target_backward, tau=0.02)
                soft_update(model.forward_1, target_f1, tau=0.02)
                soft_update(model.forward_2, target_f2, tau=0.02)
                fb_err_acc += fb_off
                cos_acc += b_cos

        mean_rew = float(buf_rew.mean().item())
        fb_sched.step()
        vel_err = float(
            torch.norm(buf_next_s_beh[:, :, :2] - buf_cmd_beh[:, :, :2], dim=-1).mean().item()
        )
        std_val = float(model.log_std.clamp(-2.6, 0.3).exp().mean().item())

        if it % 10 == 0 or it == 1 or it == args.iters:
            fps = total_steps / max(time.time() - t0, 1e-6)
            with torch.no_grad():
                b_probe = model.backward_map(
                    torch.tensor([[0.0, 0, 0, 0, 0, 0, 0], [0.45, 0, 0, 0, 0, 0, 0]], device=device)
                )
                cos_sw = float(F.cosine_similarity(b_probe[0:1], b_probe[1:2]).item())
                fwd_mask = buf_cmd_beh[:, :, 0] > 0.30
                bwd_mask = buf_cmd_beh[:, :, 0] < -0.15
                turn_mask = buf_cmd_beh[:, :, 3].abs() > 0.40
                walk_vx = float(buf_next_s_beh[:, :, 0][fwd_mask].mean().item()) if fwd_mask.any() else 0.0
                bwd_vx = float(buf_next_s_beh[:, :, 0][bwd_mask].mean().item()) if bwd_mask.any() else 0.0
                turn_wz = float(buf_next_s_beh[:, :, 3].abs()[turn_mask].mean().item()) if turn_mask.any() else 0.0
            print(
                f"Iter {it:4d}/{args.iters} | steps={total_steps/1e6:5.2f}M | fps={fps:7.0f} | "
                f"rew={mean_rew:+.4f} | falls={ep_falls:4d} | std={std_val:.3f} | "
                f"fwd={walk_vx:+.3f} bwd={bwd_vx:+.3f} wz={turn_wz:.3f} | B_cos={cos_acc/9:.3f} | v_err={vel_err:.3f}",
                flush=True,
            )

        if mean_rew > best_rew and it >= 30:
            best_rew = mean_rew
            torch.save({"model": model.state_dict(), "iter": it, "mean_rew": mean_rew}, ckpt_dir / "ibfm_best.pt")

        if it % 100 == 0 or it == args.iters:
            torch.save({"model": model.state_dict(), "iter": it, "mean_rew": mean_rew}, ckpt_dir / "ibfm_latest.pt")

    # Save final canonical checkpoint + run zero-shot reward inference
    best_path = ckpt_dir / "ibfm_best.pt"
    final_src = best_path if best_path.exists() else (ckpt_dir / "ibfm_latest.pt")
    best_ckpt = torch.load(final_src, map_location=device)
    model.load_state_dict(best_ckpt["model"])
    torch.save(best_ckpt, ckpt_dir / "ibfm_policy.pt")

    if len(beh_sample_ring) > 0:
        beh_samples = torch.cat(beh_sample_ring, dim=0)
    else:
        beh_samples = buf_next_s_beh.reshape(-1, BEHAVIOR_DIM).cpu()
    latents = infer_skill_latents(model, beh_samples, save_path=ckpt_dir / "skill_latents.npz")
    print(f"Saved I-BFM policy -> {ckpt_dir / 'ibfm_policy.pt'}", flush=True)
    print(f"Inferred {len(latents)} zero-shot skill latents -> {ckpt_dir / 'skill_latents.npz'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=1536)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--iters", type=int, default=550)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

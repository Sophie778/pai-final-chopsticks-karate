"""MuJoCo/Gymnasium contract shared by manipulation tasks."""

import os
from abc import ABC, abstractmethod
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


class BaseEnv(gym.Env, ABC):
    """Owns model/data/renderers; subclasses implement task physics and status.

    Action: world-frame xyz delta (metres), rotation-vector delta (radians),
    then 20 hand joint targets (radians). Subclasses document joint order,
    bounds, and how they translate the end-effector delta to control.
    State is privileged teacher input; qpos is the policy's proprioception.
    An empty failure_reason means no failure. Tasks use miss/drop/wrong_color
    or spill/crush/slip. Success must terminate the episode.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, scene, camera_names, instruction, state_space, *,
                 action_dim=26, width=128, height=128, frame_skip=10,
                 max_steps=200, action_space=None):
        if not isinstance(instruction, str):
            raise TypeError("instruction must be a string")
        if action_dim != 26:
            raise ValueError("shared VLA contract requires 26 actions")
        if min(width, height, frame_skip, max_steps) < 1:
            raise ValueError("sizes, frame_skip and max_steps must be positive")
        self.model = (scene if isinstance(scene, mujoco.MjModel) else
                      mujoco.MjModel.from_xml_path(str(Path(scene))))
        self.data = mujoco.MjData(self.model)
        self.camera_names = tuple(camera_names)
        if not self.camera_names or len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("camera names must be nonempty and unique")
        for name in self.camera_names:
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name) < 0:
                raise ValueError(f"unknown camera: {name}")
        self.default_instruction = instruction
        self.instruction = instruction
        self.action_dim = action_dim
        self.width, self.height = width, height
        self.frame_skip, self.max_steps = frame_skip, max_steps
        self.action_space = action_space if action_space is not None else spaces.Box(
            -np.inf, np.inf, (action_dim,), np.float32)
        if self.action_space.shape != (action_dim,):
            raise ValueError("action space must have shape (26,)")
        self.observation_space = spaces.Dict({
            "state": state_space,
            "images": spaces.Dict({name: spaces.Box(0, 255, (height, width, 3), np.uint8)
                                   for name in self.camera_names}),
            "qpos": spaces.Box(-np.inf, np.inf, (self.model.nq,), np.float32),
        })
        self.render_mode = "rgb_array"
        self._renderer = None
        self._done = True
        self.steps = 0

    @property
    def dt(self):
        return self.model.opt.timestep * self.frame_skip

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.instruction = (options or {}).get("instruction", self.default_instruction)
        if not isinstance(self.instruction, str):
            raise TypeError("instruction must be a string")
        mujoco.mj_resetData(self.model, self.data)
        self.steps, self._done = 0, False
        self.reset_task(options or {})
        mujoco.mj_forward(self.model, self.data)
        return self.observe(), self._info(False, "")

    def step(self, action):
        if self._done:
            raise RuntimeError("reset before stepping a finished environment")
        action = np.asarray(action, dtype=np.float32)
        if not np.isfinite(action).all() or not self.action_space.contains(action):
            raise ValueError("action must be finite, shape (26,), and within bounds")
        self.apply_action(action)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1
        reward, success, failure_reason = self.task_status()
        if not isinstance(success, (bool, np.bool_)) or not isinstance(failure_reason, str):
            raise TypeError("task status requires bool success and string failure_reason")
        if success and failure_reason:
            raise ValueError("success and failure cannot occur together")
        terminated = bool(success or failure_reason)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated
        return self.observe(), float(reward), terminated, truncated, self._info(success, failure_reason)

    def _info(self, success, failure_reason):
        return {"success": bool(success), "failure_reason": failure_reason,
                "instruction": self.instruction}

    def observe(self):
        return {"state": self.teacher_state(), "images": self.render(),
                "qpos": self.data.qpos.astype(np.float32).copy()}

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        images = {}
        for name in self.camera_names:
            self._renderer.update_scene(self.data, camera=name)
            images[name] = self._renderer.render().copy()
        return images

    def rerender(self, rng):
        """Randomize geom colors and lights for this render only; restore model.

        Does not step physics or modify state. Textured materials may mask geom
        colors; tasks can override this method for task-specific appearances.
        """
        rgba = self.model.geom_rgba.copy()
        diffuse = self.model.light_diffuse.copy()
        ambient = self.model.light_ambient.copy()
        try:
            self.model.geom_rgba[:, :3] = rng.uniform(.15, .95, rgba[:, :3].shape)
            self.model.light_diffuse[:] = rng.uniform(.4, 1., diffuse.shape)
            self.model.light_ambient[:] = rng.uniform(.05, .3, ambient.shape)
            return self.render()
        finally:
            self.model.geom_rgba[:] = rgba
            self.model.light_diffuse[:] = diffuse
            self.model.light_ambient[:] = ambient

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    @abstractmethod
    def reset_task(self, options):
        """Initialize task state, using self.np_random for reproducibility."""

    @abstractmethod
    def teacher_state(self):
        """Return a dict or 1-D array matching state_space."""

    @abstractmethod
    def apply_action(self, action):
        """Set controls for the next frame_skip physics steps."""

    @abstractmethod
    def task_status(self):
        """Return (reward, success, failure_reason)."""

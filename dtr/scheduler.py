"""An Euler scheduler on explicit noise levels, used for both stages of DtR.

It plugs into the official Diffusers pipelines in place of their FlowMatchEulerDiscreteScheduler, so that guidance,
positional encodings and decoding stay those of the pipeline. It evaluates the model at the given noise levels, takes
Euler steps between them, optionally damps the first clean estimate (the first-step shrink), and keeps the velocity
and the clean estimate of its last evaluation, which the switch of DtR needs.
"""
from __future__ import annotations

import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteSchedulerOutput


class DtRScheduler(FlowMatchEulerDiscreteScheduler):
    """Euler on the noise levels ``nodes`` (descending, ending above 0), then a final step to 0.

    Numerics follow the Diffusers Euler step: the state is updated in float32, the velocity enters in the model's dtype.
    """

    @classmethod
    def from_pipeline(cls, pipe, nodes, shrink: float | None = None) -> "DtRScheduler":
        nodes = [float(v) for v in nodes]
        if not nodes or any(a <= b for a, b in zip(nodes, nodes[1:])) or nodes[-1] <= 0.0:
            raise ValueError(f"noise levels must be positive and strictly decreasing, got {nodes}")
        sched = cls.from_config(pipe.scheduler.config)
        sched.nodes, sched.shrink = nodes, shrink
        sched.last_velocity = sched.last_x0 = None
        return sched

    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None, **kwargs):
        """Ignore the pipeline's own schedule and use the configured noise levels."""
        self.sigmas = torch.tensor(self.nodes + [0.0], dtype=torch.float32, device=device)
        self.timesteps = torch.tensor([v * 1000 for v in self.nodes], dtype=torch.float32, device=device)
        self.num_inference_steps = len(self.nodes)
        self._step_index = 0
        self._begin_index = None

    def step(self, model_output, timestep, sample, *args, return_dict: bool = True, **kwargs):
        i = self._step_index
        s = self.nodes[i]
        s_next = self.nodes[i + 1] if i + 1 < len(self.nodes) else 0.0
        x = sample.to(torch.float32)
        if i == 0 and self.shrink is not None:
            # first-step shrink: scale the first clean estimate x0 = x - s v by a constant, without an extra evaluation
            x0 = x - s * model_output.to(torch.float32)
            model_output = ((x - float(self.shrink) * x0) / s).to(model_output.dtype)
        v = model_output.to(torch.float32)
        dt = torch.tensor(s_next - s, dtype=torch.float32, device=x.device)
        out = x + dt * model_output
        self.last_velocity = v
        self.last_x0 = x - torch.tensor(s, dtype=torch.float32) * v
        self._step_index += 1
        out = out.to(model_output.dtype)
        if not return_dict:
            return (out,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=out)

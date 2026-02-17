"""Neural network MLP policy for RL agents."""

from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

from shooter.config import OBS_SIZE, HIDDEN1, HIDDEN2, NUM_ACTIONS, AGENT_AIM_SPEED, DT
from shooter.entities import Action


class BrainNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_SIZE, HIDDEN1),
            nn.ReLU(),
            nn.Linear(HIDDEN1, HIDDEN2),
            nn.ReLU(),
            nn.Linear(HIDDEN2, NUM_ACTIONS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Brain:
    """Wrapper around BrainNet for easy mutation, crossover, save/load."""

    def __init__(self) -> None:
        self.net = BrainNet()
        self.net.eval()

    def act(self, obs: np.ndarray) -> Action:
        """Given observation vector, return an Action."""
        with torch.no_grad():
            x = torch.from_numpy(obs).unsqueeze(0)
            out = self.net(x).squeeze(0).numpy()

        move_x = float(np.tanh(out[0]))
        move_y = float(np.tanh(out[1]))
        aim_delta = float(np.tanh(out[2])) * AGENT_AIM_SPEED * DT
        shoot = float(out[3]) > 0.0  # sigmoid threshold at 0

        return Action(move_x=move_x, move_y=move_y, aim_delta=aim_delta, shoot=shoot)

    def get_params(self) -> np.ndarray:
        """Return all network parameters as a flat numpy array."""
        params = []
        for p in self.net.parameters():
            params.append(p.data.cpu().numpy().ravel())
        return np.concatenate(params)

    def set_params(self, flat: np.ndarray) -> None:
        """Set network parameters from a flat numpy array."""
        idx = 0
        for p in self.net.parameters():
            n = p.numel()
            p.data = torch.from_numpy(
                flat[idx : idx + n].reshape(p.shape).copy()
            ).float()
            idx += n

    def copy(self) -> Brain:
        b = Brain()
        b.set_params(self.get_params())
        return b

    def save(self, path: str) -> None:
        torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> None:
        self.net.load_state_dict(torch.load(path, weights_only=True))
        self.net.eval()

    @staticmethod
    def param_count() -> int:
        b = Brain()
        return len(b.get_params())

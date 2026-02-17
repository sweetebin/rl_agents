"""Game entity dataclasses: Agent, Bullet, Particle."""

from __future__ import annotations
from dataclasses import dataclass, field
import math


@dataclass
class Agent:
    id: int
    x: float
    y: float
    angle: float = 0.0          # radians, 0 = right
    vx: float = 0.0
    vy: float = 0.0
    hp: int = 5
    shoot_cooldown: float = 0.0
    alive: bool = True
    color: tuple[int, int, int] = (200, 200, 200)
    kills: int = 0
    total_reward: float = 0.0


@dataclass
class Bullet:
    x: float
    y: float
    vx: float
    vy: float
    owner_id: int
    bounces_left: int = 3
    alive: bool = True


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    lifetime: float
    color: tuple[int, int, int] = (255, 255, 200)
    size: float = 0.5


@dataclass
class Action:
    """Agent action for one tick."""
    move_x: float = 0.0        # -1..1
    move_y: float = 0.0        # -1..1
    aim_delta: float = 0.0     # radians delta
    shoot: bool = False

"""Human input → Action each frame."""

from __future__ import annotations
import math
import pygame
from shooter.entities import Action


class HumanPlayer:
    def __init__(self, agent_id: int) -> None:
        self.agent_id = agent_id

    def get_action(self, agent_x: float, agent_y: float, s2w_fn) -> Action:
        """Read keyboard + mouse and return an Action.

        s2w_fn: callable(sx, sy) → (wx, wy) screen-to-world converter.
        """
        keys = pygame.key.get_pressed()

        # Movement
        mx, my = 0.0, 0.0
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            my -= 1.0
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            my += 1.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            mx -= 1.0
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            mx += 1.0

        # Aim at mouse cursor
        mouse_sx, mouse_sy = pygame.mouse.get_pos()
        wx, wy = s2w_fn(mouse_sx, mouse_sy)
        target_angle = math.atan2(wy - agent_y, wx - agent_x)

        # Shoot
        mouse_buttons = pygame.mouse.get_pressed()
        shoot = mouse_buttons[0] or keys[pygame.K_SPACE]

        return Action(
            move_x=mx,
            move_y=my,
            aim_delta=0.0,  # we set absolute angle in main loop
            shoot=shoot,
        ), target_angle

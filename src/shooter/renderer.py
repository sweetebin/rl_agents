"""Pygame rendering — walls, agents, bullets, particles, HUD."""

from __future__ import annotations
import math
import pygame

from shooter.config import (
    WORLD_SIZE, DEFAULT_SCREEN_W, DEFAULT_SCREEN_H,
    AGENT_RADIUS, BULLET_RADIUS, WALL_THICKNESS,
    BG_COLOR, WALL_COLOR, BULLET_COLOR, HP_BAR_BG, HP_BAR_FG,
    AGENT_MAX_HP,
)
from shooter.entities import Agent, Bullet, Particle
from shooter.game import Game


class Renderer:
    def __init__(self, width: int = DEFAULT_SCREEN_W, height: int = DEFAULT_SCREEN_H) -> None:
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode(
            (width, height), pygame.RESIZABLE
        )
        pygame.display.set_caption("RL Top-Down Shooter")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 20)
        self._update_scale()

    def _update_scale(self) -> None:
        self.scale = min(self.width, self.height) / WORLD_SIZE
        self.offset_x = (self.width - WORLD_SIZE * self.scale) / 2
        self.offset_y = (self.height - WORLD_SIZE * self.scale) / 2

    def handle_resize(self, w: int, h: int) -> None:
        self.width, self.height = w, h
        self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        self._update_scale()

    def w2s(self, wx: float, wy: float) -> tuple[int, int]:
        """World coords → screen pixels."""
        return (
            int(wx * self.scale + self.offset_x),
            int(wy * self.scale + self.offset_y),
        )

    def s2w(self, sx: int, sy: int) -> tuple[float, float]:
        """Screen pixels → world coords."""
        return (
            (sx - self.offset_x) / self.scale,
            (sy - self.offset_y) / self.scale,
        )

    def world_radius(self, r: float) -> int:
        return max(1, int(r * self.scale))

    def render(self, game: Game, extra_text: str = "") -> None:
        self.screen.fill(BG_COLOR)
        self._draw_walls(game)
        self._draw_bullets(game)
        self._draw_agents(game)
        self._draw_particles(game)
        self._draw_hud(game, extra_text)
        pygame.display.flip()

    # ── Walls ──────────────────────────────────────────────────────────

    def _draw_walls(self, game: Game) -> None:
        thickness = max(2, int(WALL_THICKNESS * self.scale))
        for x1, y1, x2, y2 in game.walls:
            pygame.draw.line(
                self.screen, WALL_COLOR,
                self.w2s(x1, y1), self.w2s(x2, y2),
                thickness,
            )

    # ── Agents ─────────────────────────────────────────────────────────

    def _draw_agents(self, game: Game) -> None:
        for agent in game.agents:
            if not agent.alive:
                continue
            sx, sy = self.w2s(agent.x, agent.y)
            r = self.world_radius(AGENT_RADIUS)

            # Body
            pygame.draw.circle(self.screen, agent.color, (sx, sy), r)
            # Dark outline
            pygame.draw.circle(self.screen, (40, 40, 40), (sx, sy), r, max(1, r // 6))

            # Direction line (gun barrel)
            barrel_len = r * 1.6
            ex = int(sx + math.cos(agent.angle) * barrel_len)
            ey = int(sy + math.sin(agent.angle) * barrel_len)
            pygame.draw.line(self.screen, (220, 220, 220), (sx, sy), (ex, ey), max(2, r // 3))

            # HP bar
            bar_w = r * 2.5
            bar_h = max(3, int(4 * self.scale / 8))
            bar_x = sx - bar_w // 2
            bar_y = sy - r - bar_h - 4
            pygame.draw.rect(self.screen, HP_BAR_BG, (bar_x, bar_y, bar_w, bar_h))
            hp_frac = max(0, agent.hp / AGENT_MAX_HP)
            fg = HP_BAR_FG if hp_frac > 0.3 else (255, 80, 40)
            pygame.draw.rect(self.screen, fg, (bar_x, bar_y, int(bar_w * hp_frac), bar_h))

    # ── Bullets ────────────────────────────────────────────────────────

    def _draw_bullets(self, game: Game) -> None:
        r = self.world_radius(BULLET_RADIUS)
        trail_r = max(1, r - 1)
        for b in game.bullets:
            sx, sy = self.w2s(b.x, b.y)
            # Trail (faded, behind)
            speed = math.sqrt(b.vx * b.vx + b.vy * b.vy)
            if speed > 0:
                trail_len = 0.6  # world units
                tx = b.x - b.vx / speed * trail_len
                ty = b.y - b.vy / speed * trail_len
                tsx, tsy = self.w2s(tx, ty)
                pygame.draw.line(self.screen, (180, 180, 120), (tsx, tsy), (sx, sy), trail_r)
            pygame.draw.circle(self.screen, BULLET_COLOR, (sx, sy), max(2, r))

    # ── Particles ──────────────────────────────────────────────────────

    def _draw_particles(self, game: Game) -> None:
        for p in game.particles:
            alpha = max(0.0, min(1.0, p.lifetime / 0.3))
            c = (
                int(p.color[0] * alpha),
                int(p.color[1] * alpha),
                int(p.color[2] * alpha),
            )
            sx, sy = self.w2s(p.x, p.y)
            r = max(1, int(p.size * self.scale * alpha))
            pygame.draw.circle(self.screen, c, (sx, sy), r)

    # ── HUD ────────────────────────────────────────────────────────────

    def _draw_hud(self, game: Game, extra_text: str) -> None:
        alive = [a for a in game.agents if a.alive]
        y = 8
        txt = self.font.render(
            f"Tick: {game.tick}  Alive: {len(alive)}/{len(game.agents)}",
            True, (200, 200, 200),
        )
        self.screen.blit(txt, (8, y))
        y += 20

        # Per-agent kill counts
        for a in sorted(game.agents, key=lambda a: -a.kills):
            status = "" if a.alive else " [DEAD]"
            txt = self.font.render(
                f"  P{a.id}: {a.kills} kills  HP={a.hp}{status}",
                True, a.color,
            )
            self.screen.blit(txt, (8, y))
            y += 18

        if extra_text:
            txt = self.font.render(extra_text, True, (180, 180, 180))
            self.screen.blit(txt, (8, self.height - 26))

    def render_status(self, lines: list[str]) -> None:
        """Draw a simple status screen (used during headless training phases)."""
        self.screen.fill(BG_COLOR)
        big_font = pygame.font.SysFont("monospace", 24)
        y = self.height // 2 - len(lines) * 18
        for line in lines:
            txt = big_font.render(line, True, (200, 200, 200))
            rect = txt.get_rect(center=(self.width // 2, y))
            self.screen.blit(txt, rect)
            y += 36
        pygame.display.flip()

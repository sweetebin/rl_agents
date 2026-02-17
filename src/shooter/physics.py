"""Collision detection, ricochet, raycasting."""

from __future__ import annotations
import math
import numpy as np
from shooter.config import (
    WORLD_SIZE, NUM_RAYS, RAY_MAX_DIST, AGENT_RADIUS, BULLET_RADIUS,
)


# ── Helpers ────────────────────────────────────────────────────────────

def _seg_closest_point(
    px: float, py: float,
    ax: float, ay: float, bx: float, by: float,
) -> tuple[float, float, float]:
    """Return (cx, cy, t) — closest point on segment ab to point p, and parameter t."""
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return ax, ay, 0.0
    t = ((px - ax) * dx + (py - ay) * dy) / len_sq
    t = max(0.0, min(1.0, t))
    return ax + t * dx, ay + t * dy, t


def circle_segment_overlap(
    cx: float, cy: float, r: float,
    x1: float, y1: float, x2: float, y2: float,
) -> tuple[bool, float, float, float]:
    """Check if circle at (cx,cy,r) overlaps segment (x1,y1)-(x2,y2).

    Returns (hit, nx, ny, penetration) where n is the push-out normal.
    """
    px, py, _ = _seg_closest_point(cx, cy, x1, y1, x2, y2)
    dx, dy = cx - px, cy - py
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-9:
        # Point is exactly on segment — compute segment normal
        sx, sy = x2 - x1, y2 - y1
        length = math.sqrt(sx * sx + sy * sy)
        if length < 1e-12:
            return False, 0.0, 0.0, 0.0
        nx, ny = -sy / length, sx / length
        return True, nx, ny, r
    if dist < r:
        nx, ny = dx / dist, dy / dist
        return True, nx, ny, r - dist
    return False, 0.0, 0.0, 0.0


def line_seg_intersect(
    ox: float, oy: float, dx: float, dy: float,
    x1: float, y1: float, x2: float, y2: float,
) -> float | None:
    """Ray (origin o, direction d) vs segment (x1,y1)-(x2,y2).

    Returns parameter t along ray (>=0), or None if no hit.
    """
    sx, sy = x2 - x1, y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-12:
        return None
    t = ((x1 - ox) * sy - (y1 - oy) * sx) / denom
    u = ((x1 - ox) * dy - (y1 - oy) * dx) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return t
    return None


def segment_normal(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Return one of the two unit normals of a segment."""
    dx, dy = x2 - x1, y2 - y1
    length = math.sqrt(dx * dx + dy * dy)
    if length < 1e-12:
        return 0.0, 1.0
    return -dy / length, dx / length


# ── Agent-wall collision (slide) ──────────────────────────────────────

def resolve_agent_walls(
    ax: float, ay: float, radius: float,
    walls: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    """Push agent out of all overlapping walls. Returns corrected (x, y)."""
    for _ in range(4):  # iterate to resolve multiple simultaneous contacts
        for x1, y1, x2, y2 in walls:
            hit, nx, ny, pen = circle_segment_overlap(ax, ay, radius, x1, y1, x2, y2)
            if hit and pen > 0:
                ax += nx * pen
                ay += ny * pen
    # Clamp to world bounds
    ax = max(radius, min(WORLD_SIZE - radius, ax))
    ay = max(radius, min(WORLD_SIZE - radius, ay))
    return ax, ay


# ── Bullet-wall collision (ricochet) ──────────────────────────────────

def bullet_wall_step(
    bx: float, by: float, bvx: float, bvy: float,
    dt: float, bounces_left: int,
    walls: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float, int, bool, float, float]:
    """Advance bullet one tick. Returns (x, y, vx, vy, bounces_left, alive, hit_x, hit_y).

    hit_x, hit_y are the position of the last ricochet (for particles), or NaN if none.
    """
    remaining_dt = dt
    hit_x, hit_y = float("nan"), float("nan")

    for _ in range(bounces_left + 1):  # max bounces per tick
        if remaining_dt <= 1e-9:
            break

        # Find earliest wall hit
        best_t = remaining_dt
        best_wall = None
        speed = math.sqrt(bvx * bvx + bvy * bvy)
        if speed < 1e-9:
            break
        dirx, diry = bvx, bvy  # not normalised — t is in seconds

        for wall in walls:
            x1, y1, x2, y2 = wall
            t = line_seg_intersect(bx, by, dirx, diry, x1, y1, x2, y2)
            if t is not None and 0.001 / speed < t < best_t:
                best_t = t
                best_wall = wall

        if best_wall is not None:
            # Move to hit point
            bx += bvx * best_t
            by += bvy * best_t
            remaining_dt -= best_t
            hit_x, hit_y = bx, by

            # Reflect velocity
            x1, y1, x2, y2 = best_wall
            nx, ny = segment_normal(x1, y1, x2, y2)
            dot = bvx * nx + bvy * ny
            bvx -= 2 * dot * nx
            bvy -= 2 * dot * ny

            bounces_left -= 1
            if bounces_left < 0:
                return bx, by, bvx, bvy, 0, False, hit_x, hit_y
        else:
            # No hit — just advance
            bx += bvx * remaining_dt
            by += bvy * remaining_dt
            remaining_dt = 0.0

    # Kill bullet if out of bounds
    if bx < 0 or bx > WORLD_SIZE or by < 0 or by > WORLD_SIZE:
        return bx, by, bvx, bvy, bounces_left, False, hit_x, hit_y

    return bx, by, bvx, bvy, bounces_left, True, hit_x, hit_y


def bullet_hits_agent(
    bx: float, by: float,
    ax: float, ay: float, agent_radius: float,
) -> bool:
    dx, dy = bx - ax, by - ay
    dist_sq = dx * dx + dy * dy
    r = BULLET_RADIUS + agent_radius
    return dist_sq < r * r


# ── Raycasting ─────────────────────────────────────────────────────────

def cast_rays(
    ox: float, oy: float, base_angle: float,
    walls: list[tuple[float, float, float, float]],
    agents: list[tuple[float, float, float, int]],   # (x, y, radius, id)
    bullets: list[tuple[float, float]],
    self_id: int,
    num_rays: int = NUM_RAYS,
    max_dist: float = RAY_MAX_DIST,
) -> np.ndarray:
    """Cast rays and return observation array of shape (num_rays * 3 + 2,).

    Per ray: (wall_dist, enemy_dist, bullet_dist) normalised to [0,1] (1=max/nothing).
    Last 2 slots reserved for hp and cooldown (filled by caller).
    """
    obs = np.ones(num_rays * 3 + 2, dtype=np.float32)
    angle_step = 2 * math.pi / num_rays

    for i in range(num_rays):
        angle = base_angle + i * angle_step
        dx = math.cos(angle)
        dy = math.sin(angle)

        # Wall distance
        best_wall_t = max_dist
        for x1, y1, x2, y2 in walls:
            t = line_seg_intersect(ox, oy, dx, dy, x1, y1, x2, y2)
            if t is not None and t < best_wall_t:
                best_wall_t = t
        obs[i * 3] = best_wall_t / max_dist

        # Enemy distance
        best_enemy_t = max_dist
        for ax, ay, ar, aid in agents:
            if aid == self_id:
                continue
            t = _ray_circle_intersect(ox, oy, dx, dy, ax, ay, ar)
            if t is not None and t < best_enemy_t:
                best_enemy_t = t
        obs[i * 3 + 1] = best_enemy_t / max_dist

        # Bullet distance
        best_bullet_t = max_dist
        for bx_, by_ in bullets:
            t = _ray_circle_intersect(ox, oy, dx, dy, bx_, by_, BULLET_RADIUS * 3)
            if t is not None and t < best_bullet_t:
                best_bullet_t = t
        obs[i * 3 + 2] = best_bullet_t / max_dist

    return obs


def _ray_circle_intersect(
    ox: float, oy: float, dx: float, dy: float,
    cx: float, cy: float, r: float,
) -> float | None:
    """Ray-circle intersection. Returns t >= 0 or None."""
    fx, fy = ox - cx, oy - cy
    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    disc_sqrt = math.sqrt(disc)
    t1 = (-b - disc_sqrt) / (2 * a)
    t2 = (-b + disc_sqrt) / (2 * a)
    if t1 >= 0:
        return t1
    if t2 >= 0:
        return t2
    return None

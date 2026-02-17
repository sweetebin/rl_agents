"""Procedural maze generation → wall segments + spawn points."""

from __future__ import annotations
import random
from shooter.config import WORLD_SIZE, MAZE_COLS, MAZE_ROWS, WALL_REMOVE_FRACTION


def generate_maze(
    cols: int = MAZE_COLS,
    rows: int = MAZE_ROWS,
    seed: int | None = None,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float]]]:
    """Return (wall_segments, spawn_points).

    wall_segments: list of (x1, y1, x2, y2) in world coordinates.
    spawn_points:  list of (x, y) centre-of-cell positions.
    """
    rng = random.Random(seed)

    cell_w = WORLD_SIZE / cols
    cell_h = WORLD_SIZE / rows

    # ── Recursive-backtracking maze ────────────────────────────────────
    visited = [[False] * cols for _ in range(rows)]
    # walls: horizontal[row][col] = True means wall on TOP of cell (row, col)
    # vertical[row][col] = True means wall on LEFT of cell (row, col)
    h_walls = [[True] * cols for _ in range(rows + 1)]
    v_walls = [[True] * (cols + 1) for _ in range(rows)]

    def _carve(r: int, c: int) -> None:
        visited[r][c] = True
        neighbours = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
        rng.shuffle(neighbours)
        for nr, nc in neighbours:
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr][nc]:
                # remove wall between (r,c) and (nr,nc)
                if nr == r - 1:
                    h_walls[r][c] = False
                elif nr == r + 1:
                    h_walls[r + 1][c] = False
                elif nc == c - 1:
                    v_walls[r][c] = False
                else:
                    v_walls[r][c + 1] = False
                _carve(nr, nc)

    # Start from a random cell
    import sys
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, cols * rows + 100))
    _carve(rng.randint(0, rows - 1), rng.randint(0, cols - 1))
    sys.setrecursionlimit(old_limit)

    # ── Remove extra interior walls for open combat areas ──────────────
    interior_h = [(r, c) for r in range(1, rows) for c in range(cols) if h_walls[r][c]]
    interior_v = [(r, c) for r in range(rows) for c in range(1, cols) if v_walls[r][c]]
    all_interior = [("h", r, c) for r, c in interior_h] + [("v", r, c) for r, c in interior_v]
    rng.shuffle(all_interior)
    remove_count = int(len(all_interior) * WALL_REMOVE_FRACTION)
    for kind, r, c in all_interior[:remove_count]:
        if kind == "h":
            h_walls[r][c] = False
        else:
            v_walls[r][c] = False

    # ── Convert to line segments ───────────────────────────────────────
    segments: list[tuple[float, float, float, float]] = []

    # Horizontal walls
    for r in range(rows + 1):
        y = r * cell_h
        c_start = None
        for c in range(cols):
            if h_walls[r][c]:
                if c_start is None:
                    c_start = c
            else:
                if c_start is not None:
                    segments.append((c_start * cell_w, y, c * cell_w, y))
                    c_start = None
        if c_start is not None:
            segments.append((c_start * cell_w, y, cols * cell_w, y))

    # Vertical walls
    for c in range(cols + 1):
        x = c * cell_w
        r_start = None
        for r in range(rows):
            if v_walls[r][c]:
                if r_start is None:
                    r_start = r
            else:
                if r_start is not None:
                    segments.append((x, r_start * cell_h, x, r * cell_h))
                    r_start = None
        if r_start is not None:
            segments.append((x, r_start * cell_h, x, rows * cell_h))

    # ── Spawn points — corners + centre ────────────────────────────────
    spawn_cells = [
        (0, 0),
        (0, cols - 1),
        (rows - 1, 0),
        (rows - 1, cols - 1),
        (rows // 2, cols // 2),
        (rows // 4, cols // 2),
        (rows * 3 // 4, cols // 2),
        (rows // 2, cols // 4),
        (rows // 2, cols * 3 // 4),
    ]
    spawn_points = [
        (c * cell_w + cell_w / 2, r * cell_h + cell_h / 2) for r, c in spawn_cells
    ]

    return segments, spawn_points

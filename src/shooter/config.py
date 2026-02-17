"""All game constants and configuration."""

import math

# ── World ──────────────────────────────────────────────────────────────
WORLD_SIZE = 100.0          # world is 100×100 units

# ── Screen ─────────────────────────────────────────────────────────────
DEFAULT_SCREEN_W = 800
DEFAULT_SCREEN_H = 800
FPS = 60
DT = 1.0 / FPS             # fixed timestep in seconds

# ── Agent ──────────────────────────────────────────────────────────────
AGENT_SPEED = 15.0          # units/s
AGENT_RADIUS = 1.0
AGENT_MAX_HP = 5
AGENT_SHOOT_COOLDOWN = 0.3  # seconds
AGENT_AIM_SPEED = math.pi * 3  # rad/s max rotation for NN agents

# ── Bullet ─────────────────────────────────────────────────────────────
BULLET_SPEED = 40.0         # units/s
BULLET_RADIUS = 0.3
BULLET_MAX_RICOCHETS = 1
BULLET_DAMAGE = 1

# ── Particles ──────────────────────────────────────────────────────────
PARTICLE_MUZZLE_COUNT = 5
PARTICLE_RICOCHET_COUNT = 8
PARTICLE_HIT_COUNT = 10
PARTICLE_DEATH_COUNT = 30
PARTICLE_LIFETIME = 0.4     # seconds
PARTICLE_SPEED = 20.0       # units/s base speed

# ── Maze / Map ─────────────────────────────────────────────────────────
MAZE_COLS = 8
MAZE_ROWS = 8
WALL_THICKNESS = 0.4        # world units (visual thickness)
WALL_REMOVE_FRACTION = 0.20 # fraction of interior walls to remove

# ── Raycasting / Observation ───────────────────────────────────────────
NUM_RAYS = 32
RAY_MAX_DIST = 50.0

# Observation vector size:  rays*(wall_dist + enemy_dist + bullet_dist) + hp + cooldown
OBS_SIZE = NUM_RAYS * 3 + 2

# ── Neural network ─────────────────────────────────────────────────────
HIDDEN1 = 128
HIDDEN2 = 64
NUM_ACTIONS = 5             # move_x, move_y, aim_delta, shoot, (unused spare)

# ── Rewards ────────────────────────────────────────────────────────────
REWARD_KILL = 10.0
REWARD_DAMAGE_DEALT = 1.0
REWARD_DAMAGE_TAKEN = -1.0
REWARD_DEATH = -10.0
REWARD_TICK_ALIVE = 0.01

# ── Training ───────────────────────────────────────────────────────────
POPULATION_SIZE = 64
GAMES_PER_GEN = 10
AGENTS_PER_GAME = 6
MAX_TICKS = 1000
ELITE_FRAC = 0.10
TOURNAMENT_K = 3
MUTATION_SIGMA = 0.1
CHECKPOINT_EVERY = 5        # save every N generations
CHECKPOINT_DIR = "checkpoints"

# ── Colors (RGB) ───────────────────────────────────────────────────────
COLORS = [
    (0, 200, 255),   # cyan
    (255, 80, 80),   # red
    (80, 255, 80),   # green
    (255, 200, 50),  # yellow
    (200, 100, 255), # purple
    (255, 140, 50),  # orange
    (50, 255, 200),  # teal
    (255, 100, 200), # pink
]

BG_COLOR = (20, 20, 30)
WALL_COLOR = (160, 160, 180)
BULLET_COLOR = (255, 255, 200)
HP_BAR_BG = (60, 60, 60)
HP_BAR_FG = (50, 220, 50)

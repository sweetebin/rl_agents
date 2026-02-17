"""Core game state & tick loop — no rendering dependency."""

from __future__ import annotations
import math
import random
import numpy as np

from shooter.config import (
    WORLD_SIZE, DT,
    AGENT_SPEED, AGENT_RADIUS, AGENT_MAX_HP, AGENT_SHOOT_COOLDOWN, AGENT_AIM_SPEED,
    BULLET_SPEED, BULLET_MAX_RICOCHETS, BULLET_DAMAGE, BULLET_RADIUS,
    REWARD_KILL, REWARD_DAMAGE_DEALT, REWARD_DAMAGE_TAKEN, REWARD_DEATH,
    REWARD_TICK_ALIVE, MAX_TICKS, COLORS, NUM_RAYS, RAY_MAX_DIST,
)
from shooter.entities import Agent, Bullet, Particle, Action
from shooter.map_gen import generate_maze
from shooter.physics import (
    resolve_agent_walls, bullet_wall_step, bullet_hits_agent, cast_rays,
)


class Game:
    def __init__(self) -> None:
        self.walls: list[tuple[float, float, float, float]] = []
        self.spawn_points: list[tuple[float, float]] = []
        self.agents: list[Agent] = []
        self.bullets: list[Bullet] = []
        self.particles: list[Particle] = []
        self.tick: int = 0
        self.done: bool = False

    def reset(self, num_agents: int, seed: int | None = None) -> dict[int, np.ndarray]:
        """Generate a new map and spawn agents. Returns initial observations."""
        rng = random.Random(seed)
        map_seed = rng.randint(0, 2**31)
        self.walls, self.spawn_points = generate_maze(seed=map_seed)
        self.bullets = []
        self.particles = []
        self.tick = 0
        self.done = False

        # Spawn agents at distinct spawn points
        spawns = list(self.spawn_points)
        rng.shuffle(spawns)
        self.agents = []
        for i in range(num_agents):
            sp = spawns[i % len(spawns)]
            a = Agent(
                id=i,
                x=sp[0], y=sp[1],
                angle=rng.uniform(0, 2 * math.pi),
                hp=AGENT_MAX_HP,
                color=COLORS[i % len(COLORS)],
            )
            self.agents.append(a)

        return self._get_observations()

    def step(
        self, actions: dict[int, Action]
    ) -> tuple[dict[int, np.ndarray], dict[int, float], bool]:
        """Advance one tick. Returns (observations, rewards, done)."""
        rewards: dict[int, float] = {a.id: 0.0 for a in self.agents}
        new_particles: list[Particle] = []

        # 1. Agent movement & aiming
        for agent in self.agents:
            if not agent.alive:
                continue
            act = actions.get(agent.id, Action())

            # Movement
            mx, my = act.move_x, act.move_y
            mag = math.sqrt(mx * mx + my * my)
            if mag > 1.0:
                mx /= mag
                my /= mag
            agent.x += mx * AGENT_SPEED * DT
            agent.y += my * AGENT_SPEED * DT
            agent.x, agent.y = resolve_agent_walls(
                agent.x, agent.y, AGENT_RADIUS, self.walls
            )

            # Aiming
            agent.angle += act.aim_delta
            agent.angle %= 2 * math.pi

            # Cooldown tick
            agent.shoot_cooldown = max(0.0, agent.shoot_cooldown - DT)

            # Survival reward
            rewards[agent.id] += REWARD_TICK_ALIVE

        # 2. Spawn bullets
        for agent in self.agents:
            if not agent.alive:
                continue
            act = actions.get(agent.id, Action())
            if act.shoot and agent.shoot_cooldown <= 0.0:
                agent.shoot_cooldown = AGENT_SHOOT_COOLDOWN
                cos_a, sin_a = math.cos(agent.angle), math.sin(agent.angle)
                spawn_dist = AGENT_RADIUS + BULLET_RADIUS + 0.2
                b = Bullet(
                    x=agent.x + cos_a * spawn_dist,
                    y=agent.y + sin_a * spawn_dist,
                    vx=cos_a * BULLET_SPEED,
                    vy=sin_a * BULLET_SPEED,
                    owner_id=agent.id,
                    bounces_left=BULLET_MAX_RICOCHETS,
                )
                self.bullets.append(b)
                # Muzzle flash particles
                new_particles.extend(
                    _muzzle_particles(b.x, b.y, agent.angle, agent.color)
                )

        # 3. Move bullets & handle wall ricochets
        for b in self.bullets:
            if not b.alive:
                continue
            old_bounces = b.bounces_left
            b.x, b.y, b.vx, b.vy, b.bounces_left, b.alive, hx, hy = (
                bullet_wall_step(b.x, b.y, b.vx, b.vy, DT, b.bounces_left, self.walls)
            )
            if b.bounces_left < old_bounces and not math.isnan(hx):
                new_particles.extend(_ricochet_particles(hx, hy))

        # 4. Bullet-agent hits
        for b in self.bullets:
            if not b.alive:
                continue
            for agent in self.agents:
                if not agent.alive:
                    continue
                if agent.id == b.owner_id:
                    continue
                if bullet_hits_agent(b.x, b.y, agent.x, agent.y, AGENT_RADIUS):
                    b.alive = False
                    agent.hp -= BULLET_DAMAGE
                    rewards[agent.id] += REWARD_DAMAGE_TAKEN
                    rewards[b.owner_id] += REWARD_DAMAGE_DEALT
                    new_particles.extend(
                        _hit_particles(b.x, b.y, agent.color)
                    )
                    if agent.hp <= 0:
                        agent.alive = False
                        rewards[agent.id] += REWARD_DEATH
                        rewards[b.owner_id] += REWARD_KILL
                        # Find owner agent and increment kills
                        for a2 in self.agents:
                            if a2.id == b.owner_id:
                                a2.kills += 1
                                break
                        new_particles.extend(
                            _death_particles(agent.x, agent.y, agent.color)
                        )
                    break  # bullet can only hit one agent

        # Clean dead bullets
        self.bullets = [b for b in self.bullets if b.alive]

        # 5. Update particles
        self._tick_particles(new_particles)

        # 6. Accumulate rewards
        for a in self.agents:
            a.total_reward += rewards.get(a.id, 0.0)

        # 7. Check done
        self.tick += 1
        alive_count = sum(1 for a in self.agents if a.alive)
        if alive_count <= 1 or self.tick >= MAX_TICKS:
            self.done = True

        return self._get_observations(), rewards, self.done

    # ── Observations ───────────────────────────────────────────────────

    def _get_observations(self) -> dict[int, np.ndarray]:
        obs: dict[int, np.ndarray] = {}
        # Build lists for raycasting
        agent_info = [
            (a.x, a.y, AGENT_RADIUS, a.id) for a in self.agents if a.alive
        ]
        bullet_info = [(b.x, b.y) for b in self.bullets]

        for a in self.agents:
            if not a.alive:
                obs[a.id] = np.zeros(NUM_RAYS * 3 + 2, dtype=np.float32)
                continue
            o = cast_rays(
                a.x, a.y, a.angle,
                self.walls, agent_info, bullet_info,
                self_id=a.id,
            )
            # Fill last 2 slots
            o[-2] = a.hp / AGENT_MAX_HP
            o[-1] = a.shoot_cooldown / AGENT_SHOOT_COOLDOWN if AGENT_SHOOT_COOLDOWN > 0 else 0.0
            obs[a.id] = o
        return obs

    # ── Particles (visual-only, ticked here for convenience) ──────────

    def _tick_particles(self, new: list[Particle]) -> None:
        self.particles.extend(new)
        alive = []
        for p in self.particles:
            p.x += p.vx * DT
            p.y += p.vy * DT
            p.lifetime -= DT
            if p.lifetime > 0:
                alive.append(p)
        self.particles = alive


# ── Particle factories ────────────────────────────────────────────────

def _muzzle_particles(x: float, y: float, angle: float, color: tuple) -> list[Particle]:
    particles = []
    rng = random.Random()
    for _ in range(5):
        spread = rng.uniform(-0.4, 0.4)
        speed = rng.uniform(10.0, 25.0)
        a = angle + spread
        particles.append(Particle(
            x=x, y=y,
            vx=math.cos(a) * speed, vy=math.sin(a) * speed,
            lifetime=rng.uniform(0.1, 0.25),
            color=(255, 220, 80),
            size=rng.uniform(0.2, 0.5),
        ))
    return particles


def _ricochet_particles(x: float, y: float) -> list[Particle]:
    particles = []
    rng = random.Random()
    for _ in range(8):
        a = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(8.0, 20.0)
        particles.append(Particle(
            x=x, y=y,
            vx=math.cos(a) * speed, vy=math.sin(a) * speed,
            lifetime=rng.uniform(0.1, 0.3),
            color=(255, 255, 180),
            size=rng.uniform(0.15, 0.35),
        ))
    return particles


def _hit_particles(x: float, y: float, color: tuple) -> list[Particle]:
    particles = []
    rng = random.Random()
    for _ in range(10):
        a = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(5.0, 18.0)
        particles.append(Particle(
            x=x, y=y,
            vx=math.cos(a) * speed, vy=math.sin(a) * speed,
            lifetime=rng.uniform(0.15, 0.35),
            color=(255, 60, 60),
            size=rng.uniform(0.2, 0.5),
        ))
    return particles


def _death_particles(x: float, y: float, color: tuple) -> list[Particle]:
    particles = []
    rng = random.Random()
    for _ in range(30):
        a = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(5.0, 30.0)
        particles.append(Particle(
            x=x, y=y,
            vx=math.cos(a) * speed, vy=math.sin(a) * speed,
            lifetime=rng.uniform(0.2, 0.6),
            color=color,
            size=rng.uniform(0.3, 0.8),
        ))
    return particles

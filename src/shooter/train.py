"""Generational evolutionary training loop."""

from __future__ import annotations
import os
import random
import time
import numpy as np

from shooter.config import (
    POPULATION_SIZE, GAMES_PER_GEN, AGENTS_PER_GAME, MAX_TICKS,
    ELITE_FRAC, TOURNAMENT_K, MUTATION_SIGMA,
    CHECKPOINT_EVERY, CHECKPOINT_DIR,
    FPS, OBS_SIZE,
)
import torch

from shooter.game import Game
from shooter.brain import Brain
from shooter.entities import Action

POPULATION_FILE = os.path.join(CHECKPOINT_DIR, "population.pt")


def save_population(population: list[Brain], gen: int, best_fit: float, avg_fit: float) -> None:
    """Save full population state to disk."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    data = {
        "gen": gen,
        "best_fit": best_fit,
        "avg_fit": avg_fit,
        "params": [b.get_params() for b in population],
    }
    torch.save(data, POPULATION_FILE)
    # Also save best brain as latest.pt
    best_idx = 0
    best_f = -float("inf")
    # We don't have per-agent fitness here, so just save first elite (index 0 after evolve)
    population[0].save(os.path.join(CHECKPOINT_DIR, "latest.pt"))


def load_population() -> tuple[list[Brain], int, float, float] | None:
    """Load population from disk. Returns (population, gen, best_fit, avg_fit) or None."""
    if not os.path.exists(POPULATION_FILE):
        return None
    data = torch.load(POPULATION_FILE, weights_only=False)
    params_list = data["params"]
    population = []
    for p in params_list:
        b = Brain()
        b.set_params(p)
        population.append(b)
    print(f"Resumed from gen {data['gen']} (best: {data['best_fit']:.1f}, avg: {data['avg_fit']:.1f})")
    return population, data["gen"], data["best_fit"], data["avg_fit"]


def _tournament_select(
    population: list[Brain],
    fitness: list[float],
    rng: random.Random,
    k: int = TOURNAMENT_K,
) -> Brain:
    indices = rng.sample(range(len(population)), k)
    best = max(indices, key=lambda i: fitness[i])
    return population[best]


def _crossover(parent_a: Brain, parent_b: Brain, rng: random.Random) -> Brain:
    pa = parent_a.get_params()
    pb = parent_b.get_params()
    mask = np.array([rng.random() < 0.5 for _ in range(len(pa))])
    child_params = np.where(mask, pa, pb)
    child = Brain()
    child.set_params(child_params)
    return child


def _mutate(brain: Brain, sigma: float, rng: random.Random) -> None:
    params = brain.get_params()
    noise = np.array([rng.gauss(0, sigma) for _ in range(len(params))], dtype=np.float32)
    brain.set_params(params + noise)


def _evolve(population, fitness, rng):
    """Selection & reproduction. Returns new population list."""
    elite_n = max(1, int(POPULATION_SIZE * ELITE_FRAC))
    ranked = sorted(range(POPULATION_SIZE), key=lambda i: fitness[i], reverse=True)
    new_pop: list[Brain] = []
    for i in ranked[:elite_n]:
        new_pop.append(population[i].copy())
    while len(new_pop) < POPULATION_SIZE:
        p1 = _tournament_select(population, fitness, rng)
        p2 = _tournament_select(population, fitness, rng)
        child = _crossover(p1, p2, rng)
        _mutate(child, MUTATION_SIGMA, rng)
        new_pop.append(child)
    return new_pop


def run_game_headless(
    brains: list[tuple[int, Brain]],
    seed: int,
) -> dict[int, float]:
    """Run one game with the given (pop_index, brain) pairs. Returns {pop_idx: reward}."""
    game = Game()
    num = len(brains)
    obs = game.reset(num, seed=seed)

    id_to_brain: dict[int, tuple[int, Brain]] = {}
    for agent, (pop_idx, brain) in zip(game.agents, brains):
        id_to_brain[agent.id] = (pop_idx, brain)

    while not game.done:
        actions: dict[int, Action] = {}
        for agent in game.agents:
            if not agent.alive:
                continue
            pop_idx, brain = id_to_brain[agent.id]
            actions[agent.id] = brain.act(obs.get(agent.id, np.zeros(OBS_SIZE, dtype=np.float32)))
        obs, rewards, done = game.step(actions)

    results: dict[int, float] = {}
    for agent in game.agents:
        pop_idx, _ = id_to_brain[agent.id]
        results[pop_idx] = agent.total_reward
    return results


def train(start_gen: int = 0, loaded_population: list[Brain] | None = None, max_gens: int = 0) -> None:
    """Headless training entry point. Resumes from checkpoint if available."""
    rng = random.Random(42)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # Try resuming
    gen = start_gen
    if loaded_population:
        population = loaded_population
    else:
        saved = load_population()
        if saved:
            population, gen, _, _ = saved
        else:
            population = [Brain() for _ in range(POPULATION_SIZE)]

    param_count = Brain.param_count()
    print(f"Population: {POPULATION_SIZE}  |  Params per brain: {param_count}")
    print(f"Games/gen: {GAMES_PER_GEN}  |  Agents/game: {AGENTS_PER_GAME}")
    print(f"Max ticks/game: {MAX_TICKS}")
    print("-" * 60)

    end_gen = gen + max_gens if max_gens > 0 else 0
    while max_gens <= 0 or gen < end_gen:
        t0 = time.time()
        fitness = [0.0] * POPULATION_SIZE

        for g in range(GAMES_PER_GEN):
            indices = rng.sample(range(POPULATION_SIZE), min(AGENTS_PER_GAME, POPULATION_SIZE))
            brains_for_game = [(idx, population[idx]) for idx in indices]
            game_seed = rng.randint(0, 2**31)
            results = run_game_headless(brains_for_game, game_seed)
            for pop_idx, reward in results.items():
                fitness[pop_idx] += reward

        best_fit = max(fitness)
        avg_fit = sum(fitness) / len(fitness)
        worst_fit = min(fitness)
        elapsed = time.time() - t0

        print(
            f"Gen {gen:4d} | Best: {best_fit:8.1f}  Avg: {avg_fit:8.1f}  "
            f"Worst: {worst_fit:8.1f} | {elapsed:.1f}s"
        )

        population = _evolve(population, fitness, rng)
        save_population(population, gen + 1, best_fit, avg_fit)
        if gen % CHECKPOINT_EVERY == 0:
            print(f"  -> Saved population checkpoint (gen {gen})")
        gen += 1


# ── Speed presets ──────────────────────────────────────────────────────
SPEED_PRESETS = [1, 2, 4, 10, 20]


def train_visual(max_gens: int = 0) -> None:
    """Train and render EVERY game live. Speed dial via 1/2/3/4 keys.

    Controls:
      1/2/3/4 — speed 1x/2x/4x/10x (sim ticks per rendered frame)
      SPACE   — skip to next game
      N       — skip to next generation (fast-forward remaining games)
      ESC     — quit
    """
    import pygame
    from shooter.renderer import Renderer

    rng = random.Random(42)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    renderer = Renderer()

    # Try resuming
    saved = load_population()
    if saved:
        population, gen, best_fit, avg_fit = saved
    else:
        population = [Brain() for _ in range(POPULATION_SIZE)]
        gen = 0
        best_fit = 0.0
        avg_fit = 0.0

    print(f"[visual] Pop: {POPULATION_SIZE} | Games/gen: {GAMES_PER_GEN} | Agents/game: {AGENTS_PER_GAME}")
    print(f"[visual] <,>=speed  SPACE=skip game  N=skip gen  ESC=quit")
    print("-" * 60)
    speed_idx = 0  # index into SPEED_PRESETS
    running = True

    while running and (max_gens <= 0 or gen < max_gens):
        fitness = [0.0] * POPULATION_SIZE
        skip_gen = False

        for g in range(GAMES_PER_GEN):
            if not running:
                break

            # Pick agents for this game
            indices = rng.sample(range(POPULATION_SIZE), min(AGENTS_PER_GAME, POPULATION_SIZE))
            brains_for_game = [(idx, population[idx]) for idx in indices]
            game_seed = rng.randint(0, 2**31)

            if skip_gen:
                # Fast-forward: run headless
                results = run_game_headless(brains_for_game, game_seed)
                for pop_idx, reward in results.items():
                    fitness[pop_idx] += reward
                continue

            # ── Rendered game ──────────────────────────────────────────
            game = Game()
            obs = game.reset(len(brains_for_game), seed=game_seed)

            id_to_brain: dict[int, tuple[int, Brain]] = {}
            for agent, (pop_idx, brain) in zip(game.agents, brains_for_game):
                id_to_brain[agent.id] = (pop_idx, brain)

            skip_game = False
            while not game.done and not skip_game and running:
                # Events
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        running = False
                    elif ev.type == pygame.VIDEORESIZE:
                        renderer.handle_resize(ev.w, ev.h)
                    elif ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_ESCAPE:
                            running = False
                        elif ev.key == pygame.K_SPACE:
                            skip_game = True
                        elif ev.key == pygame.K_n:
                            skip_game = True
                            skip_gen = True
                        elif ev.key == pygame.K_COMMA:  # < slower
                            speed_idx = max(0, speed_idx - 1)
                        elif ev.key == pygame.K_PERIOD:  # > faster
                            speed_idx = min(len(SPEED_PRESETS) - 1, speed_idx + 1)

                # Simulate N ticks per frame
                ticks_per_frame = SPEED_PRESETS[speed_idx]
                for _ in range(ticks_per_frame):
                    if game.done:
                        break
                    actions: dict[int, Action] = {}
                    for a in game.agents:
                        if not a.alive:
                            continue
                        pop_idx, brain = id_to_brain[a.id]
                        actions[a.id] = brain.act(
                            obs.get(a.id, np.zeros(OBS_SIZE, dtype=np.float32))
                        )
                    obs, rewards, done = game.step(actions)

                # Render
                spd = SPEED_PRESETS[speed_idx]
                hud = (
                    f"Gen {gen}  Game {g+1}/{GAMES_PER_GEN}  "
                    f"Best: {best_fit:.0f}  Avg: {avg_fit:.0f}  "
                    f"Speed: {spd}x  |  <,>=speed  SPACE=skip  N=next gen  ESC=quit"
                )
                renderer.render(game, hud)
                renderer.clock.tick(FPS)

            if not running:
                break

            # If game finished (rendered or skipped), finish it headless to get results
            if skip_game and not game.done:
                while not game.done:
                    actions = {}
                    for a in game.agents:
                        if not a.alive:
                            continue
                        pop_idx, brain = id_to_brain[a.id]
                        actions[a.id] = brain.act(
                            obs.get(a.id, np.zeros(OBS_SIZE, dtype=np.float32))
                        )
                    obs, rewards, done = game.step(actions)

            # Collect results
            for agent in game.agents:
                pop_idx, _ = id_to_brain[agent.id]
                fitness[pop_idx] += agent.total_reward

        if not running:
            break

        # Stats
        best_fit = max(fitness)
        avg_fit = sum(fitness) / len(fitness)
        worst_fit = min(fitness)
        print(
            f"Gen {gen:4d} | Best: {best_fit:8.1f}  Avg: {avg_fit:8.1f}  "
            f"Worst: {worst_fit:8.1f}"
        )

        # Evolve & save
        population = _evolve(population, fitness, rng)
        save_population(population, gen + 1, best_fit, avg_fit)
        gen += 1

    pygame.quit()

"""CLI entry point — play, train, or watch."""

from __future__ import annotations
import argparse
import math
import os
import sys

import numpy as np
import pygame

from shooter.config import (
    FPS, DT, AGENTS_PER_GAME, CHECKPOINT_DIR, AGENT_AIM_SPEED,
)
from shooter.entities import Action
from shooter.game import Game
from shooter.brain import Brain
from shooter.player import HumanPlayer
from shooter.renderer import Renderer
from shooter.train import train as run_training, train_visual


def _load_latest_brain() -> Brain | None:
    path = os.path.join(CHECKPOINT_DIR, "latest.pt")
    if os.path.exists(path):
        b = Brain()
        b.load(path)
        print(f"Loaded checkpoint: {path}")
        return b
    return None


def _run_play(num_bots: int = 5) -> None:
    """Human plays against NN bots (or random bots if no checkpoint)."""
    renderer = Renderer()
    game = Game()
    total_agents = 1 + num_bots
    obs = game.reset(total_agents)

    human = HumanPlayer(agent_id=0)

    # Load brains for bots
    template = _load_latest_brain()
    bot_brains: dict[int, Brain] = {}
    for a in game.agents:
        if a.id == 0:
            continue
        if template:
            bot_brains[a.id] = template.copy()
        else:
            bot_brains[a.id] = Brain()  # random weights

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                renderer.handle_resize(ev.w, ev.h)
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                obs = game.reset(total_agents)

        if game.done:
            renderer.render(game, "GAME OVER — press R to restart, ESC to quit")
            renderer.clock.tick(FPS)
            continue

        # Gather actions
        actions: dict[int, Action] = {}

        # Human
        player_agent = game.agents[0]
        if player_agent.alive:
            act, target_angle = human.get_action(
                player_agent.x, player_agent.y, renderer.s2w
            )
            # Set absolute angle for human player
            player_agent.angle = target_angle
            actions[0] = act

        # Bots
        for a in game.agents:
            if a.id == 0 or not a.alive:
                continue
            brain = bot_brains.get(a.id)
            if brain:
                actions[a.id] = brain.act(obs.get(a.id, np.zeros(98, dtype=np.float32)))
            else:
                actions[a.id] = Action()

        obs, rewards, done = game.step(actions)
        renderer.render(game, "WASD=move  Mouse=aim  Click=shoot  R=restart")
        renderer.clock.tick(FPS)

    pygame.quit()


def _run_watch(num_agents: int = AGENTS_PER_GAME) -> None:
    """Watch NN agents fight (no human player)."""
    renderer = Renderer()
    game = Game()
    obs = game.reset(num_agents)

    template = _load_latest_brain()
    brains: dict[int, Brain] = {}
    for a in game.agents:
        if template:
            brains[a.id] = template.copy()
        else:
            brains[a.id] = Brain()

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                renderer.handle_resize(ev.w, ev.h)
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                obs = game.reset(num_agents)

        if game.done:
            renderer.render(game, "GAME OVER — press R to restart, ESC to quit")
            renderer.clock.tick(FPS)
            continue

        actions: dict[int, Action] = {}
        for a in game.agents:
            if not a.alive:
                continue
            brain = brains.get(a.id)
            if brain:
                actions[a.id] = brain.act(obs.get(a.id, np.zeros(98, dtype=np.float32)))
            else:
                actions[a.id] = Action()

        obs, rewards, done = game.step(actions)
        renderer.render(game, "Watching NN agents — R=restart, ESC=quit")
        renderer.clock.tick(FPS)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="RL Top-Down Shooter")
    parser.add_argument(
        "mode",
        choices=["play", "train", "train-watch", "watch"],
        help="play: human vs bots | train: headless RL | train-watch: train + live showcase | watch: observe NN bots",
    )
    parser.add_argument("--bots", type=int, default=5, help="Number of bot agents (play/watch)")
    parser.add_argument("--gens", type=int, default=0, help="Max generations for training (0=unlimited)")
    args = parser.parse_args()

    if args.mode == "play":
        _run_play(num_bots=args.bots)
    elif args.mode == "train":
        run_training(max_gens=args.gens)
    elif args.mode == "train-watch":
        train_visual(max_gens=args.gens)
    elif args.mode == "watch":
        _run_watch(num_agents=args.bots)

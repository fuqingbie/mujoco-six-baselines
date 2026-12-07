"""Evaluation-only perturbation families that differ from action-gain training.

Used by the attribution supplementary evaluation (task A5).  The formal grid
code and the frozen evaluator are untouched: each family only supplies
conditions and, where the simulator itself must change, a vector-environment
factory that is swapped in for the duration of one evaluation loop.

Families (30 episodes per cell, reset seeds 20000-20029, deterministic actions):
  gain      uniform actuator gain g on every action dimension,
            executed = clip(g * a, action bounds) with nominal mass and friction.
            This is exactly the training-time rule of change D, so it is the
            family SR-RMA trained on ("home ground" control).
  damping   joint damping x {0.25, 0.5, 1, 2, 4} and friction x {0.5, 1, 2},
            nominal torso mass.
  gravity   gravity x {0.7, 0.85, 1.0, 1.15, 1.3} and torso mass
            x {0.7, 1.0, 1.3} of nominal, nominal friction.

Every family contains one all-nominal cell, which must reproduce the nominal
condition of the formal grid bit for bit (checked by the analysis tool).
"""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction

import numpy as np

from .. import grids as G

GAINS = (Fraction(40, 100), Fraction(60, 100), Fraction(80, 100), Fraction(100, 100),
         Fraction(120, 100), Fraction(140, 100), Fraction(160, 100))
DAMPING = (Fraction(25, 100), Fraction(50, 100), Fraction(100, 100),
           Fraction(200, 100), Fraction(400, 100))
EXT_FRICTION = (Fraction(50, 100), Fraction(100, 100), Fraction(200, 100))
GRAVITY = (Fraction(70, 100), Fraction(85, 100), Fraction(100, 100),
           Fraction(115, 100), Fraction(130, 100))
EXT_MASS = (Fraction(70, 100), Fraction(100, 100), Fraction(130, 100))

FAMILIES = ("ext_gain", "ext_damping", "ext_gravity")
COLUMNS = {
    "ext_gain": ("gain",),
    "ext_damping": ("damping_mult",),
    "ext_gravity": ("gravity_mult", "mass_mult"),
}


def _cell(index, label, mass, friction, is_nominal, **extra):
    return dict(
        condition_id=index, condition_str=label, mass_kg=float(mass),
        friction_multiplier=float(friction), is_ood=not is_nominal, is_nominal=is_nominal,
        **{name: float(value) for name, value in extra.items()},
    )


def _code(value):
    return f"{int(value * 100):03d}x100"


def grid(task: str, family: str) -> list[dict]:
    """Conditions of one external family in a fixed order (nominal mass unless varied)."""
    nominal_mass = G.nominal_torso_mass(task)  # exact value, as in the formal nominal cell
    conditions = []
    if family == "ext_gain":
        for gain in GAINS:
            conditions.append(_cell(len(conditions), f"gain{_code(gain)}", nominal_mass, 1,
                                    gain == 1, gain=gain))
    elif family == "ext_damping":
        for damping in DAMPING:
            for friction in EXT_FRICTION:
                conditions.append(_cell(
                    len(conditions), f"d{_code(damping)}_f{_code(friction)}", nominal_mass,
                    friction, damping == 1 and friction == 1, damping_mult=damping))
    elif family == "ext_gravity":
        for gravity in GRAVITY:
            for mass in EXT_MASS:
                conditions.append(_cell(
                    len(conditions), f"g{_code(gravity)}_m{_code(mass)}",
                    nominal_mass * mass, 1, gravity == 1 and mass == 1,
                    gravity_mult=gravity, mass_mult=mass))
    else:
        raise ValueError(f"unknown external grid: {family}")
    return conditions


def scale_damping(env, factor: float) -> None:
    """Multiply every joint damping coefficient, preserving structural zeros."""
    model = env._model
    model.dof_damping[:] = model.dof_damping * float(factor)


def scale_gravity(env, factor: float) -> None:
    model = env._model
    if not hasattr(env, "_ext_pristine_gravity"):
        env._ext_pristine_gravity = float(model.opt.gravity[2])
    model.opt.gravity[2] = env._ext_pristine_gravity * float(factor)


_MODIFIERS = {"ext_damping": scale_damping, "ext_gravity": scale_gravity}


class _Hook:
    """Carries the perturbation factor of the condition under evaluation."""

    def __init__(self):
        self.factor = None


@contextmanager
def external_venv(family: str):
    """Make the frozen evaluator build environments of `family` inside this block.

    The frozen loop passes only (task, (mass, friction), seeds) to the factory,
    so the caller sets `hook.factor` from the condition before each
    `evaluate_condition` call.  The gain family changes the action instead of
    the simulator, so it only needs the validity check performed here.
    """
    from ..eval import evaluator

    if family not in FAMILIES:
        raise ValueError(f"unknown external grid: {family}")
    original = evaluator.make_eval_venv
    modifier = _MODIFIERS.get(family)
    hook = _Hook()

    def factory(task, condition, seeds):
        venv = original(task, condition, seeds)
        if modifier is not None:
            if hook.factor is None:
                raise ValueError("set the perturbation factor before evaluating a condition")
            for env in venv.envs:
                modifier(env, hook.factor)
        return venv

    evaluator.make_eval_venv = factory
    try:
        yield hook
    finally:
        evaluator.make_eval_venv = original

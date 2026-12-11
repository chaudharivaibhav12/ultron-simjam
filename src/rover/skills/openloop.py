"""Open-loop baseline ("hardcoded"): looks at the part ONCE, then runs the same controller as
`scripted` toward that remembered position, with no feedback and no velocity prediction.

On Earth the part does not move, so this passes. In space after a jolt the part keeps
flying while the arm reaches for where it used to be, so it fails. That is the point:
it is the FAIL row next to the policies that close the loop.
"""
from __future__ import annotations

import numpy as np

from rover.skills import SkillResult, catch, scripted


class _Snapshot:
    """Wraps the sim so the policy only ever sees the part where it first saw it."""

    def __init__(self, sim, obj):
        self._sim, self._obj = sim, obj
        memo = getattr(sim, "_openloop_seen", None)
        if memo is None or memo[0] is not sim.data:   # one look per episode, kept across retries
            p, q, _ = sim.true_pose(obj)
            memo = sim._openloop_seen = (sim.data, (p.copy(), q.copy(), np.zeros(3)))
        self._seen = memo[1]
        self._live = False   # once the part is in the hand, the snapshot is stale anyway

    def true_pose(self, obj):
        if obj == self._obj and not self._live:
            return tuple(x.copy() for x in self._seen)
        return self._sim.true_pose(obj)

    def __getattr__(self, name):
        return getattr(self._sim, name)


def pick_place(sim, world, obj: str, target: str = "", jolt: float = 0.0, **kw):
    if obj != "battery":
        return scripted.pick_place(sim, world, obj, target, jolt, **kw)
    return with_rescue(sim, obj, lambda first: _attempt(sim, obj, jolt if first else 0.0))


def with_rescue(sim, obj, attempt):
    """Run attempt(first); if the guard interrupts to rescue another part, do that, then try again."""
    from rover.guard import Preempt
    g, first = getattr(sim, "guard", None), True
    while True:
        if g:
            g.target = obj
        try:
            return attempt(first)
        except Preempt as e:
            g.note("repair interrupted", obj)
            g.target = None
            g.rescue(catch.Arm(sim, 60), e.obj)
            g.note("repair resumed", obj)
            first = False
        finally:
            if g:
                g.target = g.holding = None
                g.committed = False


def _attempt(sim, obj, jolt):
    view = _Snapshot(sim, obj)
    arm = catch.Arm(view, 60)
    try:
        ok, _ = catch._grab(arm, obj, jolt)
    except catch.Fail as e:
        return SkillResult(False, str(e), 0.0, [obj])
    if not ok:
        return SkillResult(False, "grasp_missed", 0.0, [obj])
    view._live = True
    return _seat(sim, arm)


def _seat(sim, arm):
    """Same seating as scripted, so only the grasp differs between the two policies."""
    arm.sim = sim
    return catch.replace_battery(sim, arm=arm, grabbed=True)


catch_midair = pick_place
screw = scripted.screw
open_lid = scripted.open_lid
close_lid = scripted.close_lid

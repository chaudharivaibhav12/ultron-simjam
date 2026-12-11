"""Pretrained policy slot (stretch). Wrap Octo (or any VLA) behind the same 5 skills:
pick_place = run the policy with instruction f"pick up the {obj} and put it in the {target}"
for N steps, converting its end-effector deltas to targets via ik.move_to.
Until then every skill reports not_implemented, so the grid shows it honestly."""
from rover.skills import SkillResult


def _todo(*a, **k):
    return SkillResult(False, "not_implemented")


pick_place = catch_midair = screw = open_lid = close_lid = _todo

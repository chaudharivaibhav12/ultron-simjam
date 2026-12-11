"""Optional OpenAI planner (Stream D, later). Must stay optional: judges have no API key.
def llm_plan(command, world, lessons) -> list[{skill, args}]  -- validate names, fall back to rule_plan."""

"""The agent's decisions. Plain Python: no network and no SDK, so every rule is easy to test.

`io` is the connection to the outside world (see a2a_io.py):
  await io.report(data, text)      -> True if the arena accepted the message
  await io.tell(agent, data, text) -> the other agent's answer, as a dict
"""
import asyncio
import time

TURN_SECONDS = 36  # the arena waits 45 seconds for a turn; stop asking before that


def me_in(briefing):
    return next(a for a in briefing["agents"] if a["id"] == briefing["you"])


def others_in(briefing):
    return [a for a in briefing["agents"] if a["id"] != briefing["you"] and a["status"] != "dead"]


def my_profile(briefing, config):
    """My topics from agent_config.json, keeping only topics this arena knows."""
    known = briefing["topics"]
    return {
        "offers": [t for t in config["can_help"] if t in known],
        "needs": [t for t in config["need_help"] if t in known],
    }


def possible_helpers(briefing, profile):
    """Every (agent, topic) I am allowed to ask right now. This is where the limits are enforced."""
    me = me_in(briefing)
    if me["take_left"] <= 0:
        return []
    already = {m["topic"] for m in me["received"]}
    return [
        (agent, topic)
        for agent in others_in(briefing)
        if agent["give_left"] > 0
        for topic in profile["needs"]
        if topic in agent["offers"] and topic not in already
    ]


def may_help(briefing, profile, student_id, topic):
    """May I accept this student's request? Checked in code, never left to the LLM."""
    student = next((a for a in others_in(briefing) if a["id"] == student_id), None)
    return bool(
        student
        and me_in(briefing)["give_left"] > 0
        and student["take_left"] > 0
        and topic in profile["offers"]
        and topic in student["needs"]
        and topic not in {m["topic"] for m in student["received"]}
    )


async def publish(io, briefing, data, text):
    """Arena first. Only if it agrees, tell all the other agents (at the same time)."""
    if not await io.report(data, text):
        return False
    await asyncio.gather(*(io.tell(a, data, text) for a in others_in(briefing)), return_exceptions=True)
    return True


async def take_turn(io, briefing, config, choose):
    """My turn: publish my profile, then ask for help, one agent at a time."""
    deadline = time.monotonic() + TURN_SECONDS
    profile, me = my_profile(briefing, config), me_in(briefing)

    if (me["offers"], me["needs"]) != (profile["offers"], profile["needs"]):
        text = f"אשמח לעזור ב: {', '.join(profile['offers'])}. אשמח לקבל עזרה ב: {', '.join(profile['needs'])}."
        await publish(io, briefing, {"type": "profile", "to": "all", **profile}, text)

    options = possible_helpers(briefing, profile)
    if not options:
        return
    first, text = await choose(briefing, options, config)     # the LLM picks who to ask first
    options.insert(0, options.pop(first))

    for agent, topic in options:
        if deadline - time.monotonic() < 14:                  # not enough time for another conversation
            return
        request = {"type": "request", "to": agent["id"], "topic": topic}
        if not await io.report(request, text):
            continue
        try:
            answer = await io.tell(agent, request, text)
        except Exception as error:
            # No clear answer: the helper may have agreed. The next briefing will tell.
            print(f"no answer from {agent['id']}: {type(error).__name__}")
            return
        if answer.get("type") == "accept":
            return


async def answer_request(io, briefing, config, student_id, topic):
    """Someone asked me for help. Returns (reply, text)."""
    if may_help(briefing, my_profile(briefing, config), student_id, topic):
        match = {"type": "match", "to": "all", "student": student_id, "topic": topic}
        text = f"נקבע מפגש בנושא {topic}. בהצלחה!"
        if await publish(io, briefing, match, text):          # the arena also stops two matches at once
            return {"type": "accept", "topic": topic}, "בשמחה, קבענו!"
    text = "תודה על הפנייה, הפעם לא אוכל לעזור."
    await io.report({"type": "reject", "to": student_id, "topic": topic}, text)
    return {"type": "reject", "topic": topic}, text

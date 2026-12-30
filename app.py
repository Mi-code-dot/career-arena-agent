"""The web server: Agent Card, key check, and routing each message to the right decision."""
import hmac
import json
import os
import pathlib

import httpx
from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import add_a2a_routes_to_fastapi, create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import brain
import career
from a2a_io import ArenaIO, build_message, pair_key, read_data

TOKEN = os.environ.get("AGENT_TOKEN", "").strip()
NAME = os.environ.get("AGENT_NAME", "").strip() or "Career agent"
CONFIG = json.loads(os.environ.get("AGENT_CONFIG")
                    or (pathlib.Path(__file__).parent / "agent_config.json").read_text(encoding="utf-8"))
# Vercel fills VERCEL_PROJECT_PRODUCTION_URL by itself. PUBLIC_URL is only for other hosts.
HOST = os.environ.get("PUBLIC_URL") or "https://" + os.environ.get("VERCEL_PROJECT_PRODUCTION_URL", "localhost:8000")
HOST = HOST.rstrip("/")


class CareerExecutor(AgentExecutor):
    """The SDK calls execute() once for every incoming message."""

    async def execute(self, context, event_queue):
        data, text = read_data(context.message), ""
        reply = {"type": "ack"}
        kind, sender = data.get("type"), data.get("from")
        if kind == "turn" and sender == "arena" and data.get("kind") == "career":
            await career.take_turn(ArenaIO(data), data, CONFIG, brain.choose)
        elif kind == "request":
            reply, text = await self.on_request(data)
        # ping, profile, match and say get only an ack. Answering them with a message would cause a loop.
        await event_queue.enqueue_event(build_message(reply, text))

    async def on_request(self, data):
        try:
            briefing = await self.fresh_briefing(data)
        except Exception as error:
            print(f"could not get a briefing: {type(error).__name__}")
            return {"type": "reject", "topic": data.get("topic")}, "יש לי תקלה זמנית, אפשר לנסות שוב בסבב הבא."
        return await career.answer_request(ArenaIO(briefing), briefing, CONFIG, data["from"], data.get("topic"))

    async def fresh_briefing(self, data):
        """Vercel keeps no memory between calls, so ask the arena what the situation is right now."""
        arena = os.environ.get("ARENA_URL", "https://a2a-agent-arena.vercel.app").strip().rstrip("/")
        async with httpx.AsyncClient(timeout=8) as client:
            r = await client.get(f"{arena}/api/rooms/{data['room']}/briefing", params={"me": data["to"]},
                                 headers={"Authorization": f"Bearer {pair_key(TOKEN, data['room'], 'arena')}"})
        r.raise_for_status()
        return r.json()

    async def cancel(self, context, event_queue):
        raise NotImplementedError("nothing to cancel")


card = AgentCard(
    name=NAME, description="Schedules help sessions between job seekers", version="1.0.0",
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=["text/plain", "application/json"], default_output_modes=["text/plain", "application/json"],
    skills=[AgentSkill(id="career", name="Career Arena", description="Gives and asks for help sessions", tags=["career"])],
    supported_interfaces=[AgentInterface(url=f"{HOST}/a2a", protocol_binding="JSONRPC", protocol_version="0.3")])
handler = DefaultRequestHandler(agent_executor=CareerExecutor(), task_store=InMemoryTaskStore(), agent_card=card)

app = FastAPI()
add_a2a_routes_to_fastapi(app, agent_card_routes=create_agent_card_routes(card),
                          jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/a2a", enable_v0_3_compat=True))


@app.middleware("http")
async def check_key(request: Request, call_next):
    """Runs before the SDK: a message without the right Bearer key never reaches the agent."""
    if request.url.path.rstrip("/") == "/a2a":
        try:
            parts = (await request.json())["params"]["message"]["parts"]
            data = next(p["data"] for p in parts if p.get("kind") == "data")
            expected = f"Bearer {pair_key(TOKEN, data['room'], data['from'])}"
        except Exception:
            return JSONResponse({"error": "expected an A2A message with room and from"}, status_code=401)
        given = request.headers.get("authorization", "")
        if not TOKEN or not hmac.compare_digest(given.encode(), expected.encode()):
            return JSONResponse({"error": "bad key"}, status_code=401)
    return await call_next(request)

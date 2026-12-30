"""Sending and reading A2A messages with the official SDK, and the keys that prove who sent them."""
import hashlib
import hmac

import httpx
from a2a.client.client import ClientConfig
from a2a.client.client_factory import ClientFactory
from a2a.helpers import get_data_parts, new_data_part, new_message, new_text_part
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, Role, SendMessageRequest


def pair_key(token, room, sender):
    """The key `sender` must use when writing to me in this room."""
    return hmac.new(token.encode(), f"{room}:{sender}".encode(), hashlib.sha256).hexdigest()


def whole(value):
    """The SDK turns 300 into 300.0. Turn whole numbers back into int, at every depth."""
    if isinstance(value, dict):
        return {k: whole(v) for k, v in value.items()}
    if isinstance(value, list):
        return [whole(v) for v in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def read_data(message):
    """The data part of an A2A message, as a dict."""
    found = [d for d in get_data_parts(message.parts) if isinstance(d, dict)]
    return whole(found[0]) if found else {}


def build_message(data, text="", role=Role.ROLE_AGENT):
    parts = ([new_text_part(text)] if text else []) + [new_data_part(data)]
    return new_message(parts, role=role)


async def send(url, key, data, text, timeout):
    """Send one message with the SDK client, speaking A2A 0.3, and return the answer's data."""
    card = AgentCard(
        name="target", description="target", version="1",
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC", protocol_version="0.3")])
    async with httpx.AsyncClient(timeout=timeout, headers={"Authorization": f"Bearer {key}"}) as http:
        client = ClientFactory(ClientConfig(streaming=False, httpx_client=http)).create(card)
        request = SendMessageRequest(message=build_message(data, text, Role.ROLE_USER))
        async for event in client.send_message(request):
            if event.HasField("message"):
                return read_data(event.message)
    return {}


class ArenaIO:
    """The connection for one briefing: addresses and keys come from the arena."""
    def __init__(self, briefing):
        self.arena = briefing["arena"]
        self.base = {"room": briefing["room"], "from": briefing["you"]}

    async def report(self, data, text=""):
        try:
            answer = await send(self.arena["url"], self.arena["key"], {**self.base, **data}, text, 8)
        except Exception as error:
            print(f"arena did not answer: {type(error).__name__}")
            return False
        if answer.get("ok") is not True:
            print(f"arena refused {data['type']}: {answer.get('reason')}")
            return False
        return True

    async def tell(self, agent, data, text=""):
        timeout = 20 if data["type"] == "request" else 5
        return await send(agent["url"], agent["key"], {**self.base, **data}, text, timeout)

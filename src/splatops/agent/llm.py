import os
from dataclasses import dataclass
from threading import Lock
from time import perf_counter
from typing import Callable, Protocol

from dotenv import load_dotenv


@dataclass
class LLMReply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> LLMReply: ...


class AnthropicChatClient:
    def __init__(self):
        for key in ("NO_PROXY", "no_proxy"):
            if key in os.environ:
                hosts = (host.strip() for host in os.environ[key].replace(";", ",").split(","))
                os.environ[key] = ",".join(h for h in hosts if h and h != "[::1]")
        base_url = os.getenv("ANTHROPIC_BASE_URL") or None
        if base_url:
            os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

        from langchain_anthropic import ChatAnthropic

        self.chat = ChatAnthropic(
            model=os.environ["MODEL_ID"], api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url=base_url, max_retries=0,
        )

    def complete(self, system_prompt: str, user_prompt: str) -> LLMReply:
        start = perf_counter()
        message = self.chat.invoke([("system", system_prompt), ("human", user_prompt)])
        latency = (perf_counter() - start) * 1000
        usage = message.usage_metadata or {}
        text = message.content
        if isinstance(text, list):
            text = "".join(b if isinstance(b, str) else b.get("text", "") for b in text)
        return LLMReply(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0), latency)


class LazyAnthropicChatClient:
    def __init__(self):
        self._client: AnthropicChatClient | None = None
        self._lock = Lock()

    def complete(self, system_prompt: str, user_prompt: str) -> LLMReply:
        with self._lock:
            if self._client is None:
                load_dotenv()
                missing = [k for k in ("MODEL_ID", "ANTHROPIC_API_KEY") if not os.getenv(k, "").strip()]
                if missing:
                    raise RuntimeError("无法调用诊断模型，请配置 " + "、".join(missing))
                self._client = AnthropicChatClient()
        return self._client.complete(system_prompt, user_prompt)


class FakeLLMClient:
    def __init__(self, replies: list[str | LLMReply] | Callable[[str, str], str | LLMReply]):
        self._replies = replies if callable(replies) else iter(replies)
        self.prompts: list[tuple[str, str]] = []

    @property
    def call_count(self) -> int:
        return len(self.prompts)

    def complete(self, system_prompt: str, user_prompt: str) -> LLMReply:
        prompt = (system_prompt, user_prompt)
        self.prompts.append(prompt)
        reply = self._replies(*prompt) if callable(self._replies) else next(self._replies)
        return reply if isinstance(reply, LLMReply) else LLMReply(reply)

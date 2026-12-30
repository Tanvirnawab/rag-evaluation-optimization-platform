import httpx
import pytest

from rageval.config import Settings
from rageval.rag import llm as llm_module
from rageval.rag.llm import LLMClient, LLMError

KEY = "sk-very-secret"
MESSAGES = [{"role": "user", "content": "Hi"}]


def ok(content="Hello [1]", **extra):
    body = {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "served-model",
        "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }
    return httpx.Response(200, json=body | extra)


def failure(status):
    # The body repeats the key, as some servers do for a rejected one.
    return httpx.Response(status, headers={"retry-after-ms": "1"}, json={"error": {"message": f"bad {KEY}"}})


def client(*replies):
    """A client whose transport gives these replies in turn, and the list of requests it saw."""
    settings = Settings(_env_file=None, llm_api_key=KEY, llm_base_url="http://llm.test/v1", llm_timeout_s=5)
    llm = LLMClient(settings)
    seen, queue = [], list(replies)

    def handle(request):
        seen.append(request)
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    llm._client = llm._client.with_options(http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    return llm, seen


def test_success():
    llm, seen = client(ok())
    reply = llm.chat(MESSAGES, json_mode=True)
    assert (reply.text, reply.model) == ("Hello [1]", "served-model")
    assert (reply.prompt_tokens, reply.completion_tokens) == (7, 3)
    assert seen[0].url == "http://llm.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert b"gpt-4o-mini" in seen[0].content and b"json_object" in seen[0].content


def test_turns_are_spread_over_the_minute(monkeypatch):
    now, slept = [100.0], []
    monkeypatch.setattr(llm_module, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm_module, "sleep", slept.append)
    monkeypatch.setattr(llm_module, "_next_turns", {})
    paced = Settings(_env_file=None, llm_api_key=KEY, llm_requests_per_minute=12)
    for _ in range(3):
        LLMClient(paced).wait_turn()  # a new client for each experiment must not start a new count
    LLMClient(paced).wait_turn("another-model")
    now[0] += 60
    LLMClient(paced).wait_turn()
    assert slept == [0, 5, 10, 0, 0]


def test_without_a_limit_nothing_waits(monkeypatch):
    slept = []
    monkeypatch.setattr(llm_module, "sleep", slept.append)
    monkeypatch.setattr(llm_module, "_next_turns", {})
    llm, _ = client()
    llm.wait_turn()
    llm.wait_turn()
    assert slept == [0, 0]


def test_missing_usage_counts_as_zero_tokens():
    llm, _ = client(ok(usage=None))
    assert llm.chat(MESSAGES).prompt_tokens == 0


def test_rate_limit_is_retried():
    llm, seen = client(failure(429), ok())
    assert llm.chat(MESSAGES).text == "Hello [1]"
    assert len(seen) == 2


@pytest.mark.parametrize(
    ("replies", "message", "calls"),
    [
        ([failure(401)], "HTTP 401 (Unauthorized)", 1),
        ([failure(429)] * 3, "HTTP 429 (Too Many Requests)", 3),
        ([httpx.ReadTimeout(KEY)] * 3, "timed out after 5 s", 3),
        ([httpx.ConnectError(KEY)] * 3, "Could not connect", 3),
        ([ok(content=None)], "empty reply", 1),
        ([ok(content="  ")], "empty reply", 1),
        ([ok(choices=None)], "empty reply", 1),
        ([httpx.Response(200, html=f"<p>{KEY}</p>")], "empty reply", 1),
        ([httpx.Response(200, content=KEY, headers={"content-type": "application/json"})], "unreadable", 1),
    ],
)
def test_failures_become_short_errors_without_the_key(monkeypatch, replies, message, calls):
    monkeypatch.setattr("openai._base_client.time.sleep", lambda _: None)
    llm, seen = client(*replies)
    with pytest.raises(LLMError) as caught:
        llm.chat(MESSAGES)
    assert message in str(caught.value)
    assert KEY not in str(caught.value)
    assert caught.value.__suppress_context__ or caught.value.__context__ is None
    assert len(seen) == calls


def test_missing_key():
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        LLMClient(Settings(_env_file=None, llm_api_key=None))

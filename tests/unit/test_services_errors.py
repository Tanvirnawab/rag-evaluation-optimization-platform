from sqlalchemy.exc import OperationalError

from rageval.rag.llm import LLMError
from rageval.services.errors import Conflict, log_text, public_message


def test_messages_do_not_leak():
    assert public_message(Conflict("ok to show")) == "ok to show"
    assert public_message(LLMError("LLM server returned HTTP 500")) == "LLM server returned HTTP 500"
    assert public_message(KeyError("secret")) == "Internal error (KeyError)"
    assert "secret" not in public_message(OperationalError("secret", {}, Exception("secret")))
    assert log_text(KeyError("secret")) == "KeyError"

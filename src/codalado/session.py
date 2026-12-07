"""In-memory chat session: the message history sent with every request.

Nothing is persisted; the history lives only as long as the process.
"""

from codalado.llm_base import ChatClient, ChatReply, LLMError


class EmptyReplyError(LLMError):
    """The model answered with empty content."""


class ChatSession:
    def __init__(self, client: ChatClient) -> None:
        self.client = client
        self._messages: list[dict[str, str]] = []

    @property
    def messages(self) -> list[dict[str, str]]:
        return list(self._messages)

    def send(self, text: str) -> ChatReply:
        """Send a user message with the whole history. Raises ``LLMError`` on failure.

        On failure the history is left unchanged, so the next message is not
        sent after an unanswered one.
        """
        request = [*self._messages, {"role": "user", "content": text}]
        reply = self.client.chat(request)
        if not reply.content.strip():
            raise EmptyReplyError("the model returned an empty answer")
        self._messages = [*request, {"role": "assistant", "content": reply.content}]
        return reply

    def record(self, text: str, answer: str) -> None:
        """Add an exchange answered elsewhere (e.g. by an external model) to the history."""
        self._messages = [
            *self._messages,
            {"role": "user", "content": text},
            {"role": "assistant", "content": answer},
        ]

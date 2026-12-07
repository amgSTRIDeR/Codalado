"""Property-based tests for the External Gateway (docs/specs/02-external-gateway.md).

Invariants, checked through the public API only:

1. For any sequence of approval answers, the client is called iff the last answer
   the gateway asked for is ``Choice.SEND``, at most once, with exactly the
   messages of the last preview and the model that preview showed.
2. No previewed or sent message contains a known secret, wherever it is embedded.
3. A refusal never builds a client.
"""

from hypothesis import given
from hypothesis import strategies as st

from codalado.gateway import Attachment, Choice, ExternalRequest, Gateway, Preview
from codalado.llm_base import ChatReply, CostEstimate, Usage
from codalado.router import ExternalTier
from codalado.usage import Budget, SessionUsage

TIERS = {ExternalTier.STANDARD: "p/cheap", ExternalTier.ADVANCED: "p/strong"}
PRICES = {"p/cheap": 0.01, "p/strong": 0.05}

_answers = st.sampled_from([*Choice, "send", None, 0])
_text = st.text(max_size=40)
# At least MIN_KNOWN_SECRET_LEN characters; shorter values are not treated as secrets.
_secrets = st.text(min_size=8, max_size=20).filter(lambda value: value.strip())


class _Estimator:
    def estimate(self, model, messages, max_output_tokens) -> CostEstimate:
        return CostEstimate(10, max_output_tokens, PRICES[model])


class _World:
    def __init__(self, answers, known_secrets=()) -> None:
        self.answers = list(answers)
        self.asked: list[object] = []
        self.previews: list[Preview] = []
        self.calls: list[tuple[str, list]] = []
        self.gateway = Gateway(
            client_for=self._client_for,
            estimator=_Estimator(),
            approve=self._approve,
            tiers=TIERS,
            budget=Budget(max_request_cost_usd=0.10, max_session_cost_usd=1.0),
            max_output_tokens=64,
            session=SessionUsage(),
            known_secrets=known_secrets,
        )

    def _approve(self, preview: Preview):
        self.previews.append(preview)
        answer = self.answers.pop(0) if self.answers else Choice.CANCEL
        self.asked.append(answer)
        return answer

    def _client_for(self, model: str):
        world = self

        class _Client:
            def __init__(self) -> None:
                self.model = model

            def chat(self, messages) -> ChatReply:
                world.calls.append((model, list(messages)))
                return ChatReply("ok", [], Usage(10, 1, cost_usd=0.001))

        return _Client()


@given(
    answers=st.lists(_answers, max_size=8),
    tier=st.sampled_from(ExternalTier),
    prompt=_text.filter(str.strip),
)
def test_client_is_called_iff_the_last_answer_is_send(answers, tier, prompt) -> None:
    world = _World(answers)

    result = world.gateway.send(ExternalRequest(prompt, tier))

    last_answer_is_send = bool(world.asked) and world.asked[-1] is Choice.SEND
    assert result.sent is last_answer_is_send
    assert len(world.calls) == (1 if last_answer_is_send else 0)
    if world.calls:
        (model, messages) = world.calls[0]
        last = world.previews[-1]
        assert model == last.model == TIERS[last.tier]
        assert messages == [dict(message) for message in last.messages]


@given(
    secret=_secrets,
    prompt_parts=st.tuples(_text, _text),
    file_parts=st.tuples(_text, _text),
    in_prompt=st.booleans(),
)
def test_no_previewed_or_sent_message_contains_a_known_secret(
    secret, prompt_parts, file_parts, in_prompt
) -> None:
    world = _World([Choice.SEND], known_secrets=(secret,))
    prompt = prompt_parts[0] + (secret if in_prompt else "") + prompt_parts[1] + "?"
    attachment = Attachment("src/module.py", file_parts[0] + secret + file_parts[1])

    result = world.gateway.send(ExternalRequest(prompt, ExternalTier.STANDARD, (attachment,)))

    for preview in world.previews:
        for message in preview.messages:
            assert secret not in message["content"]
        assert secret not in preview.original_prompt
    for _, messages in world.calls:
        for message in messages:
            assert secret not in message["content"]
    if not result.sent:
        assert world.calls == []


# A secret that starts with "#" cannot be formed anew by text without "#", so every
# occurrence is one that was embedded: per-part redaction must remove it and the
# request must still go out (refusing everything would also "leak nothing").
_marked_secrets = st.text(alphabet="0123456789abcdef", min_size=7, max_size=20).map(
    lambda value: "#" + value
)
_unmarked_text = st.text(alphabet=st.characters(exclude_characters="#"), max_size=40)


@given(
    secret=_marked_secrets,
    prompt_parts=st.tuples(_unmarked_text, _unmarked_text),
    file_parts=st.tuples(_unmarked_text, _unmarked_text),
)
def test_embedded_secrets_are_redacted_and_the_request_still_goes_out(
    secret, prompt_parts, file_parts
) -> None:
    world = _World([Choice.SEND], known_secrets=(secret,))
    prompt = prompt_parts[0] + secret + prompt_parts[1]
    attachment = Attachment("src/module.py", file_parts[0] + secret + file_parts[1])

    result = world.gateway.send(ExternalRequest(prompt, ExternalTier.STANDARD, (attachment,)))

    assert result.sent is True
    (_, messages) = world.calls[0]
    assert all(secret not in message["content"] for message in messages)
    assert {(finding.source, finding.kind) for finding in world.previews[0].findings} >= {
        ("prompt", "env_value"),
        ("src/module.py", "env_value"),
    }


@given(answers=st.lists(_answers, max_size=8), tier=st.sampled_from(ExternalTier))
def test_a_refusal_never_builds_a_client(answers, tier) -> None:
    built: list[str] = []
    world = _World(answers)
    client_for = world._client_for
    world.gateway.client_for = lambda model: built.append(model) or client_for(model)

    result = world.gateway.send(ExternalRequest("task", tier))

    if not result.sent:
        assert built == []

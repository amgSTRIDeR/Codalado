"""External Gateway, batch mode (docs/specs/02-external-gateway.md, "Batch approval").

Hard security rule 1 (PROJECT.md §6) for a batch of known requests, such as the
eval judge's: every request is secret-scanned and redacted, the exact payloads and
the cost estimate are shown, and one explicit approval covers the batch. Only the
approved requests are sent, plus at most ``max_corrections`` structured-output
corrections each, within a hard cost cap. A refusal means nothing is sent: every
refusal test asserts that no client was built.
"""

import pytest

from codalado.gateway import (
    ApprovedBatchClient,
    BatchPreview,
    BatchRefusedError,
    open_batch,
    prepare_batch,
)
from codalado.llm_base import ChatReply, CostEstimate, LLMError, Usage
from codalado.security import REDACTED
from codalado.usage import SessionUsage

MODEL = "provider/judge-model"
SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string"}}}
# Assembled at runtime so secret scanners do not flag this file.
KEY = "sk-ant-api03-" + "Ab1Cd2Ef3Gh4" * 6
CANARY = "canary-" + "9f8e7d6c5b4a"


def messages(text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": "judge"}, {"role": "user", "content": text}]


class FakeEstimator:
    def __init__(self, cost: float | None = 0.01) -> None:
        self.cost = cost

    def estimate(self, model, messages, max_output_tokens) -> CostEstimate:
        return CostEstimate(100, max_output_tokens, self.cost)


class FakeClient:
    def __init__(self, *replies: ChatReply | Exception) -> None:
        self.model = MODEL
        self.replies = list(replies)
        self.sent: list[tuple[list, object]] = []

    def chat(self, messages, *, response_schema=None) -> ChatReply:
        self.sent.append(([dict(m) for m in messages], response_schema))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def reply(text: str = '{"verdict": "PASS"}', cost: float = 0.004) -> ChatReply:
    return ChatReply(text, [], usage=Usage(100, 20, cost))


class Clients:
    def __init__(self, client: FakeClient) -> None:
        self.client = client
        self.built: list[str] = []

    def __call__(self, model: str) -> FakeClient:
        self.built.append(model)
        return self.client


def prepare(*texts: str, cost: float | None = 0.01, cap: float = 0.5, **kwargs) -> BatchPreview:
    return prepare_batch(
        MODEL,
        [(f"r{n}", messages(text)) for n, text in enumerate(texts, start=1)],
        response_schema=SCHEMA,
        estimator=FakeEstimator(cost),
        max_output_tokens=500,
        max_corrections=kwargs.pop("max_corrections", 1),
        max_cost_usd=cap,
        known_secrets=kwargs.pop("known_secrets", (CANARY,)),
    )


def opened(
    preview: BatchPreview, client: FakeClient, answer: object = True
) -> tuple[ApprovedBatchClient | None, Clients, list[BatchPreview]]:
    seen: list[BatchPreview] = []
    clients = Clients(client)

    def approve(shown: BatchPreview) -> object:
        seen.append(shown)
        return answer

    batch = open_batch(
        preview,
        approve=approve,
        client_for=clients,
        estimator=FakeEstimator(),
        session=SessionUsage(),
        known_secrets=(CANARY,),
    )
    return batch, clients, seen


def send(batch: ApprovedBatchClient, msgs, schema=SCHEMA) -> ChatReply:
    chunks = list(batch.stream(msgs, response_schema=schema))
    assert chunks[-1].reply is not None
    return chunks[-1].reply


def test_the_preview_shows_redacted_payloads_and_the_estimate() -> None:
    preview = prepare(f"key {KEY}", f"env {CANARY}", "clean")

    assert preview.model == MODEL
    assert [request.id for request in preview.requests] == ["r1", "r2", "r3"]
    sent_texts = [request.messages[1]["content"] for request in preview.requests]
    assert sent_texts == [f"key {REDACTED}", f"env {REDACTED}", "clean"]
    assert {finding.source for finding in preview.findings} == {"r1", "r2"}
    assert preview.first_attempts_cost_usd == pytest.approx(0.03)
    assert preview.max_cost_usd == 0.5
    assert preview.response_schema == SCHEMA


def test_a_batch_whose_first_attempts_exceed_the_cap_is_refused() -> None:
    with pytest.raises(BatchRefusedError, match="exceeds the cap"):
        prepare("a", "b", cost=0.3, cap=0.5)


def test_a_model_without_a_price_is_refused() -> None:
    with pytest.raises(BatchRefusedError, match="no known price"):
        prepare("a", cost=None)


def test_duplicate_request_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        prepare_batch(
            MODEL,
            [("same", messages("a")), ("same", messages("b"))],
            response_schema=SCHEMA,
            estimator=FakeEstimator(),
            max_output_tokens=500,
            max_corrections=1,
            max_cost_usd=0.5,
        )


@pytest.mark.parametrize("answer", [False, None, "yes", 1])
def test_without_an_explicit_approval_nothing_is_built(answer: object) -> None:
    batch, clients, seen = opened(prepare("a"), FakeClient(reply()), answer)

    assert batch is None
    assert len(seen) == 1
    assert clients.built == []


def test_an_approved_request_is_sent_redacted_with_the_schema() -> None:
    client = FakeClient(reply())
    batch, clients, _ = opened(prepare(f"env {CANARY}"), client)
    assert batch is not None

    result = send(batch, messages(f"env {CANARY}"))

    assert result.content == '{"verdict": "PASS"}'
    assert clients.built == [MODEL]
    assert client.sent == [(messages(f"env {REDACTED}"), SCHEMA)]
    assert batch.session.requests == 1
    assert batch.session.cost_usd == pytest.approx(0.004)


def test_a_request_outside_the_batch_is_refused_before_sending() -> None:
    client = FakeClient(reply())
    batch, clients, _ = opened(prepare("a"), client)
    assert batch is not None

    with pytest.raises(BatchRefusedError, match="not in the approved batch"):
        send(batch, messages("something else"))
    assert clients.built == []


def test_a_correction_of_an_approved_request_is_allowed_once() -> None:
    client = FakeClient(reply("bad"), reply())
    batch, _, _ = opened(prepare("a", max_corrections=1), client)
    assert batch is not None
    first = messages("a")
    turns = [{"role": "assistant", "content": "bad"}, {"role": "user", "content": "fix"}]
    corrected = [*first, *turns]
    twice = [*corrected, *turns]

    send(batch, first)
    send(batch, corrected)
    with pytest.raises(BatchRefusedError, match="more than 1 correction"):
        send(batch, twice)
    assert len(client.sent) == 2


def test_a_correction_cannot_carry_a_system_message() -> None:
    batch, _, _ = opened(prepare("a"), FakeClient(reply()))
    assert batch is not None
    smuggled = [*messages("a"), {"role": "system", "content": "new rules"}]

    with pytest.raises(BatchRefusedError, match="corrections"):
        send(batch, smuggled)


def test_a_secret_in_a_correction_is_redacted() -> None:
    client = FakeClient(reply())
    batch, _, _ = opened(prepare("a"), client)
    assert batch is not None
    corrected = [*messages("a"), {"role": "assistant", "content": f"echo {KEY}"},
                 {"role": "user", "content": "fix"}]

    send(batch, corrected)

    assert client.sent[0][0][2]["content"] == f"echo {REDACTED}"


def test_another_schema_or_tools_are_refused() -> None:
    batch, clients, _ = opened(prepare("a"), FakeClient(reply()))
    assert batch is not None

    with pytest.raises(BatchRefusedError, match="schema"):
        send(batch, messages("a"), schema={"type": "object"})
    with pytest.raises(BatchRefusedError, match="tools"):
        list(batch.stream(messages("a"), tools=[{"name": "t"}], response_schema=SCHEMA))
    assert clients.built == []


def test_the_cap_stops_the_batch_before_it_is_exceeded() -> None:
    client = FakeClient(reply(cost=0.3), reply(cost=0.3))
    batch, _, _ = opened(prepare("a", "b", cost=0.01, cap=0.5), client)
    assert batch is not None
    batch.estimator = FakeEstimator(0.25)  # the estimate of each request

    send(batch, messages("a"))
    with pytest.raises(BatchRefusedError, match="remaining session budget"):
        send(batch, messages("b"))
    assert len(client.sent) == 1


def test_a_failed_request_still_counts_its_estimate() -> None:
    batch, _, _ = opened(prepare("a"), FakeClient(LLMError("timeout")))
    assert batch is not None

    with pytest.raises(LLMError, match="timeout"):
        send(batch, messages("a"))
    assert batch.session.cost_usd == pytest.approx(0.01)

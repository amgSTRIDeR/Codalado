"""Token and cost accounting for external requests in one CLI session.

Pure domain code (no I/O). The External Gateway calls ``check`` before asking
for approval and ``record`` after every request that was sent. The accounting is
conservative: when the actual cost is unknown, or the request failed after it was
sent, the pre-request upper bound is counted instead.
"""

import math
from dataclasses import dataclass

from codalado.llm_base import CostEstimate, Usage


@dataclass(frozen=True)
class Budget:
    max_request_cost_usd: float
    max_session_cost_usd: float

    def __post_init__(self) -> None:
        for name in ("max_request_cost_usd", "max_session_cost_usd"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a finite positive number, got {value}")


class SessionUsage:
    """Totals of the external requests sent in this session (in memory only)."""

    def __init__(self) -> None:
        self.requests = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0

    def check(self, estimate: CostEstimate, budget: Budget) -> str | None:
        """Reason to refuse the request, or ``None`` when it fits the budget."""
        cost = estimate.max_cost_usd
        if cost is None:
            return "the model has no known price, so the budget cannot be checked"
        if cost > budget.max_request_cost_usd:
            return (
                f"estimated cost ${cost:.4f} exceeds the per-request limit "
                f"${budget.max_request_cost_usd:.4f}"
            )
        # Same expression as in ``record``, so a request allowed here can never
        # push the total past the limit through rounding.
        if self.cost_usd + cost > budget.max_session_cost_usd:
            remaining = max(budget.max_session_cost_usd - self.cost_usd, 0.0)
            return (
                f"estimated cost ${cost:.4f} exceeds the remaining session budget "
                f"${remaining:.4f}"
            )
        return None

    def record(self, estimate: CostEstimate, actual: Usage | None) -> None:
        """Count a sent request; ``actual`` is ``None`` when it failed after sending."""
        if actual is None:
            input_tokens, output_tokens, cost = estimate.input_tokens, 0, estimate.max_cost_usd
        else:
            input_tokens, output_tokens = actual.input_tokens, actual.output_tokens
            cost = actual.cost_usd if actual.cost_usd is not None else estimate.max_cost_usd
        if cost is None:
            # Counting the request as free would let the session overspend.
            raise ValueError("cannot record a request without a known or estimated cost")
        self.requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += cost

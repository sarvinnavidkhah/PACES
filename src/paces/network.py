"""Application-level link emulation and request-response transaction accounting.

IMPORTANT: This module performs deterministic, seeded application-level network
emulation on a single host. It is NOT a measurement of physical WAN latency.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time


@dataclass(frozen=True)
class LinkCondition:
    bandwidth_mbps: float
    rtt_ms: float
    jitter_ms: float = 0.0
    queue_ms: float = 0.0
    drop_probability: float = 0.0

    @property
    def bandwidth_bps(self) -> float:
        return float(self.bandwidth_mbps) * 1e6

    def validate(self) -> None:
        if self.bandwidth_mbps <= 0 or self.rtt_ms < 0 or self.jitter_ms < 0 or self.queue_ms < 0:
            raise ValueError("invalid bandwidth or nonnegative delays")
        if not 0.0 <= self.drop_probability < 1.0:
            raise ValueError("drop_probability must be in [0,1)")


@dataclass(frozen=True)
class LinkResult:
    wire_bytes: int
    link_delay_ms: float
    rtt_ms: float
    serialization_ms: float
    queue_jitter_ms: float
    emulated: bool = True
    activation_bytes: int = 0
    return_bytes: int = 0
    jitter_sample_ms: float = 0.0
    queue_ms: float = 0.0
    loss_ms: float = 0.0


class LinkEmulator:
    """Logical request-response boundary link emulator.

    Transaction delay formula (matching manuscript Eqs. (5)-(6)):
      T_link = RTT + 1000 * 8 * (activation_bytes + return_bytes) / bandwidth_bps
               + max(0, queue_ms + jitter_sample) + loss_penalty
    Charges exactly one RTT per logical request-response boundary transaction.
    """

    def __init__(self, seed: int = 0, sleep: bool = False):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.sleep = bool(sleep)

    def transmit(self, activation_bytes: int, return_bytes: int, condition: LinkCondition) -> LinkResult:
        condition.validate()
        if activation_bytes < 0 or return_bytes < 0:
            raise ValueError("bytes must be >=0")
        wire = int(activation_bytes) + int(return_bytes)
        serial_ms = (8.0 * wire / condition.bandwidth_bps) * 1000.0
        perturb = self.rng.uniform(-condition.jitter_ms, condition.jitter_ms) if condition.jitter_ms > 0 else 0.0
        jq_ms = max(0.0, condition.queue_ms + perturb)
        # Packet loss is disabled in the main experiments. If enabled, the
        # Bernoulli penalty is a simplified retransmission model.
        loss_ms = condition.rtt_ms if (condition.drop_probability > 0.0 and self.rng.random() < condition.drop_probability) else 0.0
        delay_ms = condition.rtt_ms + serial_ms + jq_ms + loss_ms
        if self.sleep and delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        return LinkResult(
            wire_bytes=wire,
            link_delay_ms=delay_ms,
            rtt_ms=condition.rtt_ms,
            serialization_ms=serial_ms,
            queue_jitter_ms=jq_ms + loss_ms,
            emulated=True,
            activation_bytes=int(activation_bytes),
            return_bytes=int(return_bytes),
            jitter_sample_ms=perturb,
            queue_ms=condition.queue_ms,
            loss_ms=loss_ms,
        )


@dataclass(frozen=True)
class TransactionSummary:
    generated_tokens: int
    prefill_transactions: int
    decode_transactions: int
    total_transactions: int
    prefill_wire_bytes: int
    decode_wire_bytes: int
    total_wire_bytes: int
    total_rtt_ms: float
    total_serialization_ms: float
    total_link_delay_ms: float


def verify_transaction_accounting(
    generated_tokens: int,
    transactions: list[dict],
    *,
    is_split: bool,
) -> TransactionSummary:
    """Validate the manuscript's 1 prefill + (G-1) decode boundary invariant."""
    if generated_tokens <= 0:
        raise ValueError("generated_tokens must be positive")
    prefill_txs = [t for t in transactions if t.get("phase") == "prefill"]
    decode_txs = [t for t in transactions if t.get("phase") == "decode"]
    if is_split:
        if len(prefill_txs) != 1:
            raise AssertionError(f"Expected exactly 1 prefill transaction, got {len(prefill_txs)}")
        if len(decode_txs) != generated_tokens - 1:
            raise AssertionError(
                f"Expected exactly G-1={generated_tokens - 1} decode transactions, got {len(decode_txs)}"
            )
    else:
        if len(transactions) != 0:
            raise AssertionError(f"Non-split mode must have 0 boundary transactions, got {len(transactions)}")

    pre_wire = sum(int(t["activation_bytes"]) + int(t["token_return_bytes"]) for t in prefill_txs)
    dec_wire = sum(int(t["activation_bytes"]) + int(t["token_return_bytes"]) for t in decode_txs)
    total_rtt = sum(float(t.get("rtt_ms", 0.0)) for t in transactions)
    total_ser = sum(float(t.get("serialization_ms", 0.0)) for t in transactions)
    total_link = sum(float(t.get("emulated_link_ms", 0.0)) for t in transactions)
    return TransactionSummary(
        generated_tokens=generated_tokens,
        prefill_transactions=len(prefill_txs),
        decode_transactions=len(decode_txs),
        total_transactions=len(transactions),
        prefill_wire_bytes=pre_wire,
        decode_wire_bytes=dec_wire,
        total_wire_bytes=pre_wire + dec_wire,
        total_rtt_ms=total_rtt,
        total_serialization_ms=total_ser,
        total_link_delay_ms=total_link,
    )

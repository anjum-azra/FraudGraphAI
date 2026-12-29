"""Incremental, memory-bounded causal historical state for offline and online parity."""

from __future__ import annotations

import math
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RollingWindowEvent:
    """Compact event stored in bounded per-account rolling queues."""

    step: int
    amount: float
    counterparty: str
    tx_type: str


@dataclass(slots=True)
class AccountHistory:
    """Point-in-time summary state for an account strictly prior to current step."""

    out_count: int = 0
    in_count: int = 0
    total_sent: float = 0.0
    total_received: float = 0.0
    max_out_amount: float = 0.0
    max_in_amount: float = 0.0
    last_tx_step: int = -1
    last_out_step: int = -1
    last_in_step: int = -1
    out_mean: float = 0.0
    out_m2: float = 0.0
    in_mean: float = 0.0
    in_m2: float = 0.0
    type_counts: dict[str, int] = field(default_factory=dict)
    counterparties: set[str] = field(default_factory=set)
    out_window: deque[RollingWindowEvent] = field(default_factory=deque)
    in_window: deque[RollingWindowEvent] = field(default_factory=deque)

    @property
    def total_tx_count(self) -> int:
        return self.out_count + self.in_count

    @property
    def out_std(self) -> float:
        if self.out_count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.out_m2 / (self.out_count - 1)))

    @property
    def in_std(self) -> float:
        if self.in_count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.in_m2 / (self.in_count - 1)))

    def prune_windows(self, current_step: int, max_window_hours: int) -> None:
        """Drop rolling events strictly older than `current_step - max_window_hours`."""
        cutoff = current_step - max_window_hours
        while self.out_window and self.out_window[0].step < cutoff:
            self.out_window.popleft()
        while self.in_window and self.in_window[0].step < cutoff:
            self.in_window.popleft()


@dataclass(slots=True)
class PairHistory:
    """Directed (orig -> dest) historical interaction stats strictly prior to current step."""

    tx_count: int = 0
    total_amount: float = 0.0
    last_step: int = -1

    @property
    def mean_amount(self) -> float:
        return self.total_amount / self.tx_count if self.tx_count > 0 else 0.0


class HistoricalState:
    """Mutable causal state container guaranteeing step-level point-in-time isolation."""

    def __init__(
        self,
        *,
        max_window_hours: int = 72,
        min_train_step: int = 1,
        max_tracked_counterparties: int = 10_000,
    ) -> None:
        self.max_window_hours = max_window_hours
        self.min_train_step = min_train_step
        self.max_tracked_counterparties = max_tracked_counterparties
        self.accounts: dict[str, AccountHistory] = {}
        self.pairs: dict[tuple[str, str], PairHistory] = {}
        self.last_committed_step: int = 0

    def get_account(self, account_id: str) -> AccountHistory | None:
        """Read-only lookup for an account's historical state."""
        return self.accounts.get(account_id)

    def get_pair(self, orig: str, dest: str) -> PairHistory | None:
        """Read-only lookup for a directed (orig, dest) pair."""
        return self.pairs.get((orig, dest))

    def _get_or_create_account(self, account_id: str) -> AccountHistory:
        acc = self.accounts.get(account_id)
        if acc is None:
            acc = AccountHistory()
            self.accounts[account_id] = acc
        return acc

    def commit_transaction(
        self,
        *,
        step: int,
        tx_type: str,
        amount: float,
        orig: str,
        dest: str,
    ) -> None:
        """Update account and pair state AFTER scoring step `step` (never using labels)."""
        amt = float(amount) if math.isfinite(amount) and amount >= 0.0 else 0.0

        # Origin account outgoing update (Welford mean/M2 + bounded queue)
        orig_acc = self._get_or_create_account(orig)
        orig_acc.prune_windows(step, self.max_window_hours)
        orig_acc.out_count += 1
        orig_acc.total_sent += amt
        if amt > orig_acc.max_out_amount:
            orig_acc.max_out_amount = amt
        orig_acc.last_tx_step = step
        orig_acc.last_out_step = step
        delta = amt - orig_acc.out_mean
        orig_acc.out_mean += delta / orig_acc.out_count
        delta2 = amt - orig_acc.out_mean
        orig_acc.out_m2 += delta * delta2
        orig_acc.type_counts[tx_type] = orig_acc.type_counts.get(tx_type, 0) + 1
        if len(orig_acc.counterparties) < self.max_tracked_counterparties:
            orig_acc.counterparties.add(dest)
        orig_acc.out_window.append(
            RollingWindowEvent(step=step, amount=amt, counterparty=dest, tx_type=tx_type)
        )

        # Destination account incoming update
        dest_acc = self._get_or_create_account(dest)
        dest_acc.prune_windows(step, self.max_window_hours)
        dest_acc.in_count += 1
        dest_acc.total_received += amt
        if amt > dest_acc.max_in_amount:
            dest_acc.max_in_amount = amt
        dest_acc.last_tx_step = step
        dest_acc.last_in_step = step
        d_delta = amt - dest_acc.in_mean
        dest_acc.in_mean += d_delta / dest_acc.in_count
        d_delta2 = amt - dest_acc.in_mean
        dest_acc.in_m2 += d_delta * d_delta2
        if len(dest_acc.counterparties) < self.max_tracked_counterparties:
            dest_acc.counterparties.add(orig)
        dest_acc.in_window.append(
            RollingWindowEvent(step=step, amount=amt, counterparty=orig, tx_type=tx_type)
        )

        # Directed pair update
        pair_key = (orig, dest)
        pair = self.pairs.get(pair_key)
        if pair is None:
            pair = PairHistory()
            self.pairs[pair_key] = pair
        pair.tx_count += 1
        pair.total_amount += amt
        pair.last_step = step

        if step > self.last_committed_step:
            self.last_committed_step = step

    def save(self, path: str | Path) -> Path:
        """Persist trusted internal HistoricalState snapshot for checkpoint/replay restoration."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return out

    @classmethod
    def load(cls, path: str | Path) -> HistoricalState:
        """Load a previously serialized HistoricalState snapshot."""
        with Path(path).open("rb") as fh:
            loaded = pickle.load(fh)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected HistoricalState, got {type(loaded).__name__}")
        return loaded

    def summary(self) -> dict[str, Any]:
        """Return lightweight diagnostic counts of tracked state."""
        return {
            "tracked_accounts": len(self.accounts),
            "tracked_pairs": len(self.pairs),
            "last_committed_step": self.last_committed_step,
            "max_window_hours": self.max_window_hours,
        }

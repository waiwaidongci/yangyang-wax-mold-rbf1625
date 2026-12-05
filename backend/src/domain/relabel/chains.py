"""Detect the crossed wrong-label chains ("串错号的几件").

When labels were re-applied against a wrong mapping, the currently attached
number on piece ``i`` is the correct number of another piece.  Following the
relation

    piece i  --carries number w(i)-->  the piece whose target is w(i)

produces directed cycles: a cycle is exactly one "串" of crossed wrong labels
(e.g. ``P2 carries 03, P3 carries 06, P6 carries 02`` -> chain
``P2 -> P3 -> P6 -> P2``).

The workflow keeps a stable snapshot of each registered chain's required
peels; a chain may only be re-labelled (补贴) after every wrong label in that
chain has been peeled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

Id = Any


def chain_key(members: Sequence[Id]) -> str:
    """Stable identity for a member set, independent of cycle orientation."""
    return "chain:" + ",".join(sorted(str(m) for m in members))


@dataclass
class WrongChain:
    """One registered crossed-label chain and the peels it waits for."""

    chain_id: str
    members: list[Id]
    #: The wrong number that was attached to each member when registered.
    required_peels: dict[Id, Id] = field(default_factory=dict)
    origin: str = "detected"  # "detected" | "declared"
    registered_revision: int = 0

    def pending_peels(self, peeled: Sequence[tuple[Id, Id]]) -> list[dict[str, Any]]:
        """Return the required wrong labels not yet peeled.

        ``peeled`` is the chronological list of ``(item_id, number)`` peel
        events for the tray.
        """
        peeled_set = {(item, number) for item, number in peeled}
        pending = []
        for member in self.members:
            number = self.required_peels.get(member)
            if number is None:
                continue
            if (member, number) not in peeled_set:
                pending.append({"item_id": member, "number": number})
        return pending

    def is_cleared(self, peeled: Sequence[tuple[Id, Id]]) -> bool:
        return not self.pending_peels(peeled)

    def status(
        self,
        peeled: Sequence[tuple[Id, Id]],
        attached: Mapping[Id, Id | None] | None = None,
        target: Mapping[Id, Id] | None = None,
    ) -> dict[str, Any]:
        pending = self.pending_peels(peeled)
        resolved = False
        if attached is not None and target is not None:
            resolved = all(attached.get(m) == target.get(m) for m in self.members)
        return {
            "chain_id": self.chain_id,
            "origin": self.origin,
            "members": list(self.members),
            "required_peels": {str(k): v for k, v in self.required_peels.items()},
            "cleared": not pending,
            "resolved": resolved,
            "pending_peels": pending,
            "registered_revision": self.registered_revision,
        }


def detect_cycles(
    item_ids: Sequence[Id],
    target: Mapping[Id, Id],
    attached: Mapping[Id, Id | None],
) -> list[list[Id]]:
    """Return the directed cycles of the crossed-label graph.

    ``target`` is the authoritative item -> original-number mapping;
    ``attached`` is the number currently on each physical piece.  Only
    mismatched pieces participate; each node follows the owner of the label it
    currently carries.
    """
    owner: dict[Id, Id] = {}
    for item in item_ids:
        number = target.get(item)
        if number is not None:
            owner[number] = item

    graph: dict[Id, Id] = {}
    for item in item_ids:
        current = attached.get(item)
        correct = target.get(item)
        if current is None or current == correct:
            continue
        nxt = owner.get(current)
        if nxt is not None and nxt != item:
            graph[item] = nxt

    cycles: list[list[Id]] = []
    state: dict[Id, int] = {}  # 0 unvisited, 1 on stack, 2 done
    stack: list[Id] = []

    def dfs(node: Id) -> None:
        state[node] = 1
        stack.append(node)
        nxt = graph.get(node)
        if nxt is not None and nxt in graph:
            if state.get(nxt, 0) == 0:
                dfs(nxt)
            elif state.get(nxt) == 1:
                start = stack.index(nxt)
                cycles.append(stack[start:])
        stack.pop()
        state[node] = 2

    for node in graph:
        if state.get(node, 0) == 0:
            dfs(node)
    return cycles


def build_chain(
    members: Sequence[Id],
    attached: Mapping[Id, Id | None],
    *,
    origin: str = "declared",
    revision: int = 0,
    chain_id: str | None = None,
) -> WrongChain:
    """Snapshot a chain's members and the wrong labels currently attached."""
    required: dict[Id, Id] = {}
    for member in members:
        current = attached.get(member)
        if current is not None:
            required[member] = current
    return WrongChain(
        chain_id=chain_id or chain_key(members),
        members=list(members),
        required_peels=required,
        origin=origin,
        registered_revision=revision,
    )

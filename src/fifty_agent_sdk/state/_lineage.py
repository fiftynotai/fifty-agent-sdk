"""Branch-lineage arithmetic shared by the three state stores (BR-031).

A fork records the *count* of parent messages it inherits, so truncating a
branch changes what every descendant's count refers to. Before BR-031 the
stores removed the target's own messages and left the descendants' counts
alone, which had two effects: messages appended to the target after the
truncation showed up in the history of an existing fork, and truncating that
fork at its own reported head deleted the fork's own messages.

:func:`plan_truncation` computes both halves of a truncation from the lineage
and the message counts, so the stores only have to apply it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class TruncationPlan:
    """What one ``truncate_after`` call has to write.

    Attributes:
        keep_own: How many of the target branch's own messages survive.
        anchors: New ``forked_from_sequence`` per branch, only for branches
            whose stored value changes.
    """

    keep_own: int
    anchors: dict[str, int] = field(default_factory=dict)


def plan_truncation(
    branch_map: Mapping[str, tuple[str | None, int | None]],
    own_counts: Mapping[str, int],
    target: str,
    sequence: int,
) -> TruncationPlan:
    """Plan the truncation of ``target`` to its first ``sequence`` messages.

    ``sequence`` is a position in the target's *materialized* history, the
    numbering ``head_sequence`` reports. A stored anchor can be higher than
    the parent's length when an earlier release truncated the parent, so
    positions are computed from the clamped anchor, as the stores' reads do.

    A descendant keeps the messages it still inherits and all of its own.
    Its anchor drops to the inherited messages that survive, and anchors
    further down shift by the same number of removed messages.

    Args:
        branch_map: ``branch_id -> (parent_branch_id, forked_from_sequence)``.
        own_counts: Own-message count per branch; a missing branch has none.
        target: The branch to truncate; must be in ``branch_map``.
        sequence: Last materialized position to keep. Values below the
            inherited prefix empty the branch's own messages only.

    Returns:
        The surviving own-message count and the anchors to rewrite.
    """
    # Clamped anchor of the target: walk to the root, then fold back down.
    chain = [target]
    parent = branch_map[target][0]
    while parent is not None:
        chain.append(parent)
        parent = branch_map[parent][0]
    chain.reverse()
    inherited = 0
    length = own_counts.get(chain[0], 0)
    for branch_id in chain[1:]:
        inherited = min(branch_map[branch_id][1] or 0, length)
        length = inherited + own_counts.get(branch_id, 0)

    own = own_counts.get(target, 0)
    keep_own = min(max(sequence - inherited, 0), own)

    children: dict[str, list[str]] = {}
    for branch_id, (parent_id, _anchor) in branch_map.items():
        if parent_id is not None:
            children.setdefault(parent_id, []).append(branch_id)

    # Each entry: a branch, its old length, and the removed span of its old
    # positions as (start, count). Positions up to start stay, positions in
    # the span collapse onto start, later ones shift down by count.
    anchors: dict[str, int] = {}
    pending = [(target, length, inherited + keep_own, own - keep_own)]
    while pending:
        branch_id, old_length, start, removed = pending.pop()
        for child in children.get(branch_id, ()):
            stored = branch_map[child][1] or 0
            old_anchor = min(stored, old_length)
            lost = min(max(old_anchor - start, 0), removed)
            new_anchor = old_anchor - lost
            if new_anchor != stored:
                anchors[child] = new_anchor
            pending.append((child, old_anchor + own_counts.get(child, 0), new_anchor, lost))
    return TruncationPlan(keep_own=keep_own, anchors=anchors)


__all__ = ["TruncationPlan", "plan_truncation"]

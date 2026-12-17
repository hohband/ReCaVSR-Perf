"""Pure-Python helpers for ReCaVSR streaming state (usable without torch GPU)."""

from __future__ import annotations

from typing import Iterable

DIT_ACTIONS = {
    "none": (0, False),
    "recent_1": (1, False),
    "recent_2": (2, False),
    "recent_4": (4, False),
    "anchor": (0, True),
    "recent_2_anchor": (2, True),
    "recent_4_anchor": (4, True),
}


def action_capacity(action: str, anchors: int = 2) -> int:
    recent, use_anchor = DIT_ACTIONS[action]
    return recent + (anchors if use_anchor else 0)


def retained_frames(indices, action, *, initial=5, stride=6, anchors=2):
    recent, use_anchor = DIT_ACTIONS[action]
    keep = set(indices[-recent:]) if recent else set()
    if use_anchor:
        keep.update(
            [i for i in indices if i >= initial and (i - initial) % stride == 0][
                -anchors:
            ]
        )
    return tuple(i for i in indices if i in keep)


class RoutedCachePlanner:
    """Mirror FixedKVCache frame/slot metadata and write plans without tensors."""

    def __init__(self, action: str, *, initial=5, stride=6, anchors=2):
        if action not in DIT_ACTIONS:
            raise ValueError(action)
        self.action = action
        self.initial, self.stride, self.anchors = initial, stride, anchors
        self.capacity = action_capacity(action, anchors)
        self.frame_to_slot: dict[int, int] = {}
        self.next_latent_frame = 0

    def metadata(self, origin: int, train_frames: int = 22):
        valid = [False] * self.capacity
        positions = [0] * self.capacity
        for frame, slot in self.frame_to_slot.items():
            mapped = frame - origin
            if mapped < 0 or mapped >= train_frames:
                raise ValueError(
                    f"KV frame {frame} outside RoPE interval origin={origin}"
                )
            valid[slot] = True
            positions[slot] = mapped
        return valid, positions

    def commit_plan(self, start: int, frames: int) -> list[int]:
        if start != self.next_latent_frame:
            raise ValueError(
                f"Expected latent start {self.next_latent_frame}, got {start}"
            )
        old_ids = tuple(sorted(self.frame_to_slot))
        candidates = tuple(sorted(old_ids + tuple(range(start, start + frames))))
        selected = retained_frames(
            candidates,
            self.action,
            initial=self.initial,
            stride=self.stride,
            anchors=self.anchors,
        )
        remain = {i: s for i, s in self.frame_to_slot.items() if i in selected}
        free = iter(sorted(set(range(self.capacity)) - set(remain.values())))
        src = [-1] * self.capacity
        for frame in selected:
            if frame in remain:
                continue
            slot = next(free)
            offset = frame - start
            if offset < 0:
                raise RuntimeError("Retention tried to resurrect an evicted frame.")
            src[slot] = offset
            remain[frame] = slot
        self.frame_to_slot = remain
        self.next_latent_frame += frames
        return src

    def copy(self) -> "RoutedCachePlanner":
        other = RoutedCachePlanner(
            self.action,
            initial=self.initial,
            stride=self.stride,
            anchors=self.anchors,
        )
        other.frame_to_slot = dict(self.frame_to_slot)
        other.next_latent_frame = self.next_latent_frame
        return other


def make_planners(actions: Iterable[str], router: dict) -> dict[str, RoutedCachePlanner]:
    anchor = router.get("anchor", {})
    out = {}
    for action in sorted({a for a in actions if action_capacity(a) > 0}):
        out[action] = RoutedCachePlanner(
            action,
            initial=int(anchor.get("initial_index", 5)),
            stride=int(anchor.get("stride_latents", 6)),
            anchors=int(anchor.get("capacity_latents", 2)),
        )
    return out


def rope_positions(start: int, frames: int, train_frames: int = 22):
    origin = max(0, start + frames - train_frames)
    query = list(range(start - origin, start - origin + frames))
    return origin, query

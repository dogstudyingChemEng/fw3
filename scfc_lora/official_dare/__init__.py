"""CrossNER integration of the pinned, unmodified MergeLM implementation."""

from .bridge import DEFAULT_UPSTREAM, OFFICIAL_COMMIT, load_official, merge_deltas

__all__ = ["DEFAULT_UPSTREAM", "OFFICIAL_COMMIT", "load_official", "merge_deltas"]

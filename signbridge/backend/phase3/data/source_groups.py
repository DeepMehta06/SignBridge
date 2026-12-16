"""Source-video grouping of iSign uids.

iSign uids carry the only available source metadata. Three families occur in v1.1:

* ``<12-hex>-<n>``: segment ``n`` of a source video.
* ``<11-char YouTube id>--<n>``: segment ``n`` of a YouTube video.
* ``<11-char YouTube id>_<w|d|e1..e4>``: one dictionary entry (word, definition, example
  sentences) recorded in a single video; the texts of one id are the word, its definition and
  sentences using it, so they share the sign itself.

``manifest_builder._uid_group`` (used to make the existing split) misses the dictionary family
and treats each such clip as its own group, which let 219 entries straddle train/val/test.
``source_group`` is the corrected rule; the existing manifests are kept as built and affected
evaluation clips are quarantined instead of re-splitting.
"""

from __future__ import annotations

import re

_SOURCE_RE = re.compile(
    r"^(?:(?P<segment>.+?)-{1,2}\d+|(?P<dictionary>[A-Za-z0-9_-]{11})_[a-z]\d*)$"
)


def source_group(uid: str) -> str:
    m = _SOURCE_RE.match(uid)
    if not m:
        return uid
    return m.group("segment") or m.group("dictionary")

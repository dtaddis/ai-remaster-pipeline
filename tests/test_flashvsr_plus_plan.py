import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import upscale_video as u  # noqa: E402

FPS = 24000 / 1001


def coverage(plan):
    """Source ranges in stitch order: each chunk's blend with the previous one, then its main part."""
    pieces = []
    for start, end, trim, head, tail in plan:
        if head:
            pieces.append((start + trim, start + trim + head))
        pieces.append((start + trim + head, end - tail))
    return pieces


def check(plan, total):
    position = 0
    for begin, end in coverage(plan):
        assert begin == position and end > begin
        position = end
    assert position == total
    for previous, chunk in zip(plan, plan[1:]):
        assert chunk[3] == previous[4]


def test_joins_only_on_cuts_when_shots_fit():
    cuts = [300, 650, 900, 1500]
    plan = u.flashvsr_plus_chunk_plan(2000, FPS, 30, cuts, 8, 24)
    check(plan, 2000)
    assert all(trim == head == tail == 0 for _start, _end, trim, head, tail in plan)
    assert {start for start, *_ in plan[1:]} <= set(cuts)
    assert all(end - start <= round(30 * FPS) for start, end, *_ in plan)


def test_long_shot_split_evenly_with_crossfades():
    plan = u.flashvsr_plus_chunk_plan(3200, FPS, 30, [100, 3000, 3100], 8, 24)
    check(plan, 3200)
    assert sum(1 for chunk in plan if chunk[3]) == 4
    # The shots before and after the long one share chunks with its first and last parts.
    assert plan[0][:2] == (0, 704) and plan[-2][1] == 3100


def test_no_cuts_splits_evenly():
    plan = u.flashvsr_plus_chunk_plan(1000, FPS, 30, [], 8, 24)
    check(plan, 1000)
    assert len(plan) == 2


def test_one_chunk_without_a_length():
    assert u.flashvsr_plus_chunk_plan(500, FPS, 0, [200], 8, 24) == [(0, 500, 0, 0, 0)]

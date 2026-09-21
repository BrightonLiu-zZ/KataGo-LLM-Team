"""CPU unit tests for the DAPO group selection (no GPU, no TRL):

    python src/model_training/test_dapo_sampling.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dapo_sampling import SpareStream, select_groups  # noqa: E402

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(f"{name} {detail}".strip())


def test_selection():
    check("live groups are preferred",
          select_groups([False, True, False, True], 2) == [1, 3])
    check("dead groups fill the batch when live ones run out",
          select_groups([False, True, False, False], 3) == [0, 1, 2])
    check("order is preserved", select_groups([True] * 4, 2) == [0, 1])
    check("all-dead still returns a full batch",
          len(select_groups([False] * 6, 4)) == 4)
    check("all-live is a no-op on the first groups",
          select_groups([True] * 6, 4) == [0, 1, 2, 3])
    check("never returns more than asked",
          len(select_groups([True] * 8, 4)) == 4)


def test_spare_stream():
    data = [{"i": i} for i in range(5)]
    s = SpareStream(data, seed=1)
    rows = s.take(2, 3)
    check("take repeats each prompt num_generations times", len(rows) == 6)
    check("repeats are contiguous", rows[0] == rows[1] == rows[2])
    check("prompts differ", rows[0] != rows[3])
    seen = [s.take(1, 1)[0]["i"] for _ in range(20)]
    check("the stream never runs out", len(seen) == 20)
    check("the stream cycles the whole dataset", set(seen) == {0, 1, 2, 3, 4})


def main():
    test_selection()
    test_spare_stream()
    for f in FAILED:
        print(f"FAIL  {f}")
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

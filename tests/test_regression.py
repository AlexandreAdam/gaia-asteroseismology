"""Golden-number regression: the study steps must reproduce the numbers frozen before a refactor."""
import json

import pytest
from update_golden import CACHED_STEPS, GOLDEN, GOLDEN_CACHED, caches_present, run_steps


@pytest.mark.slow
def test_study_numbers_unchanged(tmp_path):
    golden = json.loads(GOLDEN.read_text())
    numbers = run_steps(tmp_path)
    changed = {k: (golden.get(k), numbers.get(k))
               for k in golden.keys() | numbers.keys() if golden.get(k) != numbers.get(k)}
    assert not changed, f"{len(changed)} numbers changed (golden, new): {changed}"


@pytest.mark.slow
@pytest.mark.skipif(not caches_present(), reason="needs the caches in data/ (hours to regenerate)")
def test_cached_study_numbers_unchanged(tmp_path):
    """Steps 04 and 06, run from the caches, reproduce their frozen numbers (about 2 min)."""
    golden = json.loads(GOLDEN_CACHED.read_text())
    numbers = run_steps(tmp_path, CACHED_STEPS, with_caches=True)
    changed = {k: (golden.get(k), numbers.get(k))
               for k in golden.keys() | numbers.keys() if golden.get(k) != numbers.get(k)}
    assert not changed, f"{len(changed)} numbers changed (golden, new): {changed}"

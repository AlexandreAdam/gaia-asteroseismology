"""Golden-number regression: the fast study steps must reproduce the frozen numbers."""
import json

import pytest
from update_golden import GOLDEN, run_steps


@pytest.mark.slow
def test_study_numbers_unchanged(tmp_path):
    golden = json.loads(GOLDEN.read_text())
    numbers = run_steps(tmp_path)
    changed = {k: (golden.get(k), numbers.get(k))
               for k in golden.keys() | numbers.keys() if golden.get(k) != numbers.get(k)}
    assert not changed, f"{len(changed)} numbers changed (golden, new): {changed}"

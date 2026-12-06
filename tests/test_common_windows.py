"""DR4's common windows in named versions (T1.28 R5, ``observations.common_dimming``): the current version, the reading of
a file's version from its times when it records none, and one version per set of files."""
import numpy as np
import pytest

from gaia_asteroseismology.observations import common_dimming as cd


def _mission_times(n, seed=0):
    """n epoch times spread over DR4's span (TCB days since 2010.0)."""
    start = 6863.0 - cd.TIME_TO_BJD                                     # 2014-07-25 in BJD − 2 450 000
    return np.random.default_rng(seed).uniform(start, start + cd.MISSION_DAYS, n)


def test_the_versions_nest_and_the_current_one_is_the_default():
    """dr4-w1 widens dr4-w0's dimming windows (every time inside w0 is inside w1), shares its bright window, and is what the
    functions apply by default; an unknown version is refused."""
    t = _mission_times(200_000)
    w0, w1 = cd.in_common_windows(t, "dr4-w0"), cd.in_common_windows(t, "dr4-w1")
    assert np.all(w1[w0]) and w1.sum() > w0.sum()
    assert cd.CURRENT_WINDOWS == "dr4-w1"
    np.testing.assert_array_equal(cd.in_common_windows(t), w1)
    np.testing.assert_array_equal(cd.in_common_dimming(t), cd.in_common_dimming(t, "dr4-w1"))
    assert cd.windows_length("dr4-w1") > cd.windows_length("dr4-w0") > 30
    with pytest.raises(ValueError, match="unknown common-windows version"):
        cd.in_common_windows(t, "dr4-w9")


def test_a_files_version_is_read_from_its_times():
    """Many epochs: an epoch inside w0's windows means kept; inside w1's only, w0 dropped; inside neither, w1 dropped.
    A star's few epochs with none inside cannot tell (unknown); one inside a window still proves the file kept them."""
    t = _mission_times(20_000)
    assert cd.windows_from_times(t) == cd.KEPT
    assert cd.windows_from_times(t[~cd.in_common_windows(t, "dr4-w0")]) == "dr4-w0"
    assert cd.windows_from_times(t[~cd.in_common_windows(t, "dr4-w1")]) == "dr4-w1"
    few = t[:200][~cd.in_common_windows(t[:200], "dr4-w1")]
    assert cd.windows_from_times(few) == cd.UNKNOWN
    inside = 7152.0 - cd.TIME_TO_BJD
    assert cd.windows_from_times(np.append(few, inside)) == cd.KEPT
    assert cd.windows_from_times(np.append(t[~cd.in_common_windows(t, "dr4-w1")], np.nan)) == "dr4-w1"


def test_a_recorded_version_wins_and_one_set_of_files_has_one_version():
    """The header's ``common_windows`` (text or bytes) wins over the times; files of two versions are refused, files
    whose version is unknown do not count against the others."""
    t = _mission_times(20_000)
    assert cd.windows_of({"common_windows": b"dr4-w0"}, t) == "dr4-w0"
    assert cd.windows_of({}, t) == cd.KEPT
    assert cd.one_version({"dr4-w1": 3, cd.UNKNOWN: 2}, "x") == "dr4-w1"
    assert cd.one_version({cd.UNKNOWN: 2}, "x") == cd.UNKNOWN
    with pytest.raises(ValueError, match="different common windows"):
        cd.one_version({"dr4-w1": 3, cd.KEPT: 1}, "the quiet stars' clean files")

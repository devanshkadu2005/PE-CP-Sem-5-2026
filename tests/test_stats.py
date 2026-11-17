from promptlens import stats


def test_win_rate_counts_ties_half():
    assert stats.win_rate(["improved", "tie", "original", "improved"]) == 0.625


def test_win_rate_empty():
    assert stats.win_rate([]) == 0.0

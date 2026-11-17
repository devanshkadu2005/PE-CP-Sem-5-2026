from promptlens import stats


def test_win_rate_counts_ties_half():
    assert stats.win_rate(["improved", "tie", "original", "improved"]) == 0.625


def test_win_rate_empty():
    assert stats.win_rate([]) == 0.0


def test_cohen_kappa_perfect():
    assert stats.cohen_kappa(["1", "2", "1", "2"], ["1", "2", "1", "2"]) == 1.0


def test_cohen_kappa_chance():
    assert stats.cohen_kappa(["1", "1", "2", "2"], ["1", "2", "1", "2"]) == 0.0


def test_cohen_kappa_all_same_label_is_one():
    assert stats.cohen_kappa(["1", "1"], ["1", "1"]) == 1.0


def test_precision_recall():
    assert stats.precision_recall([True, True, False, False], [True, False, True, False]) == (0.5, 0.5)


def test_precision_recall_zero_denominators():
    assert stats.precision_recall([False], [False]) == (0.0, 0.0)

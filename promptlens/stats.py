SCORES = {"improved": 1.0, "tie": 0.5, "original": 0.0}


def win_rate(winners: list[str]) -> float:
    """Share of runs the improved prompt won; a tie counts as half."""
    return sum(SCORES[w] for w in winners) / len(winners) if winners else 0.0


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two raters beyond chance."""
    n = len(a)
    if n == 0:
        return 0.0
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(label) / n) * (b.count(label) / n) for label in set(a) | set(b))
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def precision_recall(pred: list[bool], truth: list[bool]) -> tuple[float, float]:
    tp = sum(p and t for p, t in zip(pred, truth))
    fp = sum(p and not t for p, t in zip(pred, truth))
    fn = sum(t and not p for p, t in zip(pred, truth))
    return (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0)

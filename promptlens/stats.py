SCORES = {"improved": 1.0, "tie": 0.5, "original": 0.0}


def win_rate(winners: list[str]) -> float:
    """Share of runs the improved prompt won; a tie counts as half."""
    return sum(SCORES[w] for w in winners) / len(winners) if winners else 0.0

"""Batch evaluation: python evaluate.py run [--limit N] | summary"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from promptlens import core, llm  # noqa: E402

DATA = Path("data/prompts.csv")
RESULTS_DIR = Path("results")
RESULTS = RESULTS_DIR / "results.jsonl"


def _read_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(limit: int | None = None, data: Path = DATA, out: Path = RESULTS) -> None:
    rows = pd.read_csv(data, dtype=str).fillna("")
    if limit:
        rows = rows.head(limit)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_results(out)}
    for r in rows.to_dict("records"):
        if r["id"] in done:
            continue
        try:
            prompt = core.validate_prompt(r["prompt"])
            analysis = core.analyze(prompt)
            rw = core.rewrite(prompt, analysis)
            filled = core.fill_placeholders(rw["improved"], {}, rw["placeholders"])
            comparison = core.compare(prompt, filled)
        except (llm.LLMError, ValueError) as e:
            print(f"{r['id']}: error: {e}")
            continue
        record = {"id": r["id"], "domain": r["domain"], "source": r["source"], "prompt": prompt,
                  "analysis": analysis, "rewrite": rw, "improved_filled": filled, "compare": comparison}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{r['id']}: win_rate={comparison['win_rate']:.2f}")


def summary(results: Path = RESULTS, out_dir: Path = RESULTS_DIR) -> None:
    records = _read_results(results)
    if not records:
        print("No results yet. Run: python evaluate.py run")
        return
    df = pd.DataFrame([{
        "id": r["id"], "domain": r["domain"], "prompt": r["prompt"],
        "win_rate": r["compare"]["win_rate"],
        "avg_tokens_original": r["compare"]["avg_tokens_original"],
        "avg_tokens_improved": r["compare"]["avg_tokens_improved"],
        "avg_score": r["analysis"]["score"]} for r in records])
    cols = ["win_rate", "avg_tokens_original", "avg_tokens_improved", "avg_score"]
    table = pd.concat([df[cols].mean().to_frame("overall").T, df.groupby("domain")[cols].mean()])
    table.insert(0, "n", [len(df)] + [int(x) for x in df.groupby("domain").size()])
    table = table.round(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "summary.csv", index_label="group")
    print(table.to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    table["win_rate"].plot.bar(ax=ax, color="#4c78a8")
    ax.axhline(0.5, color="red", linestyle="--")
    ax.text(len(table) - 0.5, 0.51, "no difference", color="red", ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("win rate of improved prompt")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "win_rate_by_domain.png", dpi=150)
    plt.close(fig)

    losses = df[df["win_rate"] < 0.5].copy()
    losses["token_increase"] = losses["avg_tokens_improved"] - losses["avg_tokens_original"]
    losses[["id", "domain", "prompt", "win_rate", "token_increase"]].to_csv(out_dir / "losses.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluate.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="analyze, rewrite and compare every prompt in data/prompts.csv")
    p_run.add_argument("--limit", type=int, default=None)
    sub.add_parser("summary", help="write summary.csv, chart and losses.csv")
    args = parser.parse_args()
    if args.cmd == "run":
        run(limit=args.limit)
    elif args.cmd == "summary":
        summary()


if __name__ == "__main__":
    main()

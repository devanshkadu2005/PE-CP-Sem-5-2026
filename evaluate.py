"""Evidence for the report. Nothing here needs an API key or an internet connection.

python evaluate.py lint                 rule-based analysis of every prompt in data/prompts.csv
python evaluate.py offline-test         a small local model answers the original and the edited prompt; our code checks the answers
python evaluate.py offline-summary      compliance numbers from that run
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from promptlens import core, lint, local  # noqa: E402

DATA = Path("data/prompts.csv")
RESULTS_DIR = Path("results")
OFFLINE = RESULTS_DIR / "offline_test.jsonl"


# ---------------------------------------------------------------- loading

def _read_csv(path: Path) -> pd.DataFrame:
    """UTF-8 (with or without BOM), falling back to the cp1252 that Excel's plain 'CSV' save uses."""
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=str, encoding="cp1252")


def _load_prompts(path: Path) -> list[dict]:
    """Read the prompt CSV. Accepts id,domain,source,prompt or a form-style export (Domain, Quality, Prompt_Text)."""
    df = _read_csv(path)
    aliases = {"prompt_text": "prompt", "prompts": "prompt", "text": "prompt"}
    df.columns = [aliases.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
    if "prompt" not in df.columns:
        raise ValueError(f"{path} needs a 'prompt' column (or 'Prompt_Text'); found: {list(df.columns)}")
    df = df.fillna("")
    if "id" not in df.columns:
        df["id"] = [f"p{i:03d}" for i in range(1, len(df) + 1)]  # numbered by row, so ids stay stable on re-runs
    for col, default in (("domain", ""), ("source", "form"), ("quality", "")):
        if col not in df.columns:
            df[col] = default
    df["domain"] = df["domain"].str.strip().str.lower()
    df["quality"] = df["quality"].str.strip().str.lower()
    df = df[df["prompt"].str.strip() != ""]
    if df["id"].duplicated().any():
        raise ValueError(f"duplicate ids in {path}: {sorted(df['id'][df['id'].duplicated()].unique())}")
    return df.to_dict("records")


def _read_results(path: Path) -> list[dict]:
    """Read a .jsonl results file, skipping a line cut off by Ctrl+C."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            pass
    return records


def _ensure_newline(path: Path) -> None:
    """A run killed mid-write leaves a partial last line; start the next record on a fresh line."""
    if path.exists() and path.stat().st_size and path.read_bytes()[-1:] != bytes([10]):
        with path.open("ab") as f:
            f.write(bytes([10]))


# ---------------------------------------------------------------- lint report

def lint_report(data: Path = DATA, out_dir: Path = RESULTS_DIR) -> dict:
    """Run the rule engine over every prompt: score before and after accepting every suggestion, rule frequencies,
    and (if the CSV has a Quality column) whether the score separates the team's Good prompts from the Bad ones."""
    records, rule_rows = [], []
    for r in _load_prompts(data):
        try:
            before = lint.analyze(r["prompt"])
        except ValueError:
            continue
        prompt, sugg = core.validate_prompt(r["prompt"]), before["suggestions"]
        try:
            improved = core.apply(prompt, sugg)
            after = lint.analyze(improved)
            # where does the gain come from: the "add" suggestions (role, format...) or the cuts and replacements?
            adds = lint.analyze(core.apply(prompt, sugg, {x["id"] for x in sugg if x["kind"] == "add"}))["score"]
            rest = lint.analyze(core.apply(prompt, sugg, {x["id"] for x in sugg if x["kind"] != "add"}))["score"]
        except ValueError:  # accepting the suggestions emptied the prompt: nothing to compare
            continue
        for s in before["suggestions"]:
            rule_rows.append({"rule": s["rule"], "principle": s["principle"], "kind": s["kind"], "id": r["id"]})
        records.append({
            "id": r["id"], "domain": r["domain"], "quality": r["quality"], "task_type": before["task_type"],
            "score_before": before["score"], "score_after": after["score"],
            "score_adds_only": adds, "score_cuts_replaces": rest,
            "tokens_before": before["tokens"], "tokens_after": after["tokens"], "suggestions": len(before["suggestions"]),
            "tokens_saved_by_cuts": sum(s["tokens_saved"] for s in before["suggestions"]),
            "injection_flag": before["risk"]["flag"], "prompt": r["prompt"], "improved": improved})
    if not records:
        raise ValueError(f"No usable prompts in {data}.")
    df = pd.DataFrame(records)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "lint_report.csv", index=False, encoding="utf-8-sig")

    cols = ["score_before", "score_after", "tokens_before", "tokens_after", "suggestions"]
    groups = {"all prompts": df}
    for q in sorted(x for x in df["quality"].unique() if x):
        groups[f"{q} (team label)"] = df[df["quality"] == q]
    for d in sorted(x for x in df["domain"].unique() if x):
        groups[d] = df[df["domain"] == d]
    table = pd.DataFrame({n: {"n": len(g), **g[cols].mean().round(2).to_dict()} for n, g in groups.items()}).T
    table["n"] = table["n"].astype(int)
    table.to_csv(out_dir / "lint_summary.csv", index_label="group", encoding="utf-8-sig")
    rules = (pd.DataFrame(rule_rows).groupby(["rule", "principle", "kind"])["id"].agg(times="count", prompts="nunique")
             .reset_index().sort_values("times", ascending=False)) if rule_rows else pd.DataFrame()
    rules.to_csv(out_dir / "lint_by_rule.csv", index=False, encoding="utf-8-sig")

    def separate(column):  # share of (good, bad) pairs where the good prompt ranks higher; a tie counts half
        g_, b_ = df[df["quality"] == "good"][column], df[df["quality"] == "bad"][column]
        if not len(g_) or not len(b_):
            return None
        return sum(1.0 if g > b else 0.5 if g == b else 0.0 for g in g_ for b in b_) / (len(g_) * len(b_))

    good, bad = df[df["quality"] == "good"]["score_before"], df[df["quality"] == "bad"]["score_before"]
    separation, by_length = separate("score_before"), separate("tokens_before")
    gain_adds = float((df["score_adds_only"] - df["score_before"]).mean())
    gain_rest = float((df["score_cuts_replaces"] - df["score_before"]).mean())

    fig, ax = plt.subplots(figsize=(6.5, 4))
    plot = table.loc[[n for n in table.index if n == "all prompts" or "team label" in n], ["score_before", "score_after"]]
    plot.plot.bar(ax=ax, color=["#d93025", "#188038"])
    ax.set_ylim(0, 10)
    ax.set_ylabel("PromptLens score (out of 10)")
    ax.set_xlabel("")
    ax.legend(["as written", "after accepting every suggestion"])
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / "score_before_after.png", dpi=150)
    plt.close(fig)

    print(table.to_string())
    if separation is not None:
        print(f"\nThe score ranks a Good prompt above a Bad one in {separation:.0%} of Good/Bad pairs "
              f"(good mean {good.mean():.1f}, bad mean {bad.mean():.1f}). For comparison, prompt length alone does so in "
              f"{by_length:.0%}, so say which is the stronger evidence.")
    print(f"\nScore gain from accepting only the 'add' suggestions (role, format, example...): {gain_adds:+.2f}; "
          f"only the cuts and replacements: {gain_rest:+.2f}. The gain is mostly structure the checklist itself rewards.")
    print("\nMost frequent rules:\n" + (rules.head(8).to_string(index=False) if len(rules) else "(none)"))
    return {"n": len(df), "mean_before": float(df["score_before"].mean()), "mean_after": float(df["score_after"].mean()),
            "separation": separation, "separation_by_length": by_length, "gain_adds_only": gain_adds,
            "gain_cuts_replaces": gain_rest, "table": table, "rules": rules}


# ---------------------------------------------------------------- offline test (small local model + our checks)

def offline_test(data: Path = DATA, out: Path = OFFLINE, limit: int | None = None, runs: int = 2, compare_fn=None) -> None:
    """For each prompt: the small local model answers the original and the edited prompt (every suggestion accepted);
    our code checks both answers. Resumable. Stops cleanly if the local model is not available."""
    compare_fn = compare_fn or local.compare
    rows = _load_prompts(data)
    rows = rows[:limit] if limit else rows
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_results(out)}
    for r in rows:
        if r["id"] in done:
            continue
        print(f"{r['id']}: working...", flush=True)
        try:
            prompt = core.validate_prompt(r["prompt"])
            edited = core.apply(prompt, lint.analyze(prompt)["suggestions"])
            # a prompt with nothing to accept is not compared with itself: identical prompts prove nothing
            result = compare_fn(prompt, edited, runs=runs) if edited != prompt else None
        except local.LocalModelError as e:
            print(f"{r['id']}: stopped: {e}")
            return
        except ValueError as e:
            print(f"{r['id']}: error: {e}")
            continue
        _ensure_newline(out)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "domain": r["domain"], "quality": r["quality"], "prompt": prompt,
                                "edited": edited, "result": result}, ensure_ascii=False) + "\n")
        print(f"{r['id']}: " + ("unchanged, not compared" if result is None else "ok"), flush=True)


def offline_summary(out: Path = OFFLINE) -> dict:
    records = _read_results(out)
    if not records:
        print("No offline results yet. Run: python evaluate.py offline-test")
        return {}
    mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    compared = [r["result"] for r in records if r.get("result")]
    added = [x for x in compared if x["compliance_edited"] is not None]
    own = [x for x in compared if x["own_rate_original"] is not None]
    summary = {
        "prompts": len(records),
        "added_limits_n": len(added),
        "added_limits_original": mean([x["compliance_original"] for x in added]),
        "added_limits_edited": mean([x["compliance_edited"] for x in added]),
        "checks": sum(len(r["checks_edited"]) for x in compared for r in x["runs"]),
        "checks_passed_original": sum(c["passed"] for x in compared for r in x["runs"] for c in r["checks_original"]),
        "checks_passed_edited": sum(c["passed"] for x in compared for r in x["runs"] for c in r["checks_edited"]),
        "own_limits_n": len(own),
        "own_limits_original": mean([x["own_rate_original"] for x in own]),
        "own_limits_edited": mean([x["own_rate_edited"] for x in own]),
        "compared": len(compared),
        "tokens_before": mean([x["tokens_prompt_original"] for x in compared]),
        "tokens_after": mean([x["tokens_prompt_edited"] for x in compared]),
    }
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    print(f"{summary['prompts']} prompts; {summary['compared']} had edits and were tested with the small local model.")
    print(f"Limits and formats stated by the edited prompt, which includes the user's own ({summary['added_limits_n']} prompts): "
          f"answers obey them {pct(summary['added_limits_original'])} of the time for the original vs "
          f"{pct(summary['added_limits_edited'])} for the edit (per prompt). Per check: "
          f"{summary['checks_passed_original']}/{summary['checks']} vs {summary['checks_passed_edited']}/{summary['checks']}.")
    print(f"The user's OWN limits ({summary['own_limits_n']} prompts): "
          f"{pct(summary['own_limits_original'])} obeyed by the original vs {pct(summary['own_limits_edited'])} by the edit.")
    if compared:
        print(f"Prompt length for the edited ones: about {summary['tokens_before']:.0f} tokens -> {summary['tokens_after']:.0f} tokens.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluate.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("lint", help="rule-based report over data/prompts.csv")
    p_off = sub.add_parser("offline-test", help="small local model answers original vs edited; our code checks the answers")
    p_off.add_argument("--limit", type=int, default=None)
    p_off.add_argument("--runs", type=int, default=2)
    sub.add_parser("offline-summary", help="compliance numbers from the offline test")
    args = parser.parse_args()
    try:
        if args.cmd == "lint":
            lint_report()
        elif args.cmd == "offline-test":
            offline_test(limit=args.limit, runs=args.runs)
        else:
            offline_summary()
    except ValueError as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()

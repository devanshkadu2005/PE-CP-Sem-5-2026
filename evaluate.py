"""Batch evaluation: python evaluate.py run [--limit N] | summary"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from promptlens import core, llm, stats  # noqa: E402

DATA = Path("data/prompts.csv")
RESULTS_DIR = Path("results")
RESULTS = RESULTS_DIR / "results.jsonl"


def _read_csv(path: Path) -> pd.DataFrame:
    """UTF-8 (with or without BOM), falling back to the cp1252 that Excel's plain 'CSV' save uses."""
    try:
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=str, encoding="cp1252")


def _read_results(path: Path) -> list[dict]:
    """Read results.jsonl, skipping a line cut off by Ctrl+C."""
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


def _load_prompts(path: Path) -> list[dict]:
    """Read the prompt CSV. Accepts id,domain,source,prompt or a form-style export (Domain, Prompt_Text, ...)."""
    df = _read_csv(path)
    aliases = {"prompt_text": "prompt", "prompts": "prompt", "text": "prompt"}
    df.columns = [aliases.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
    if "prompt" not in df.columns:
        raise ValueError(f"{path} needs a 'prompt' column (or 'Prompt_Text'); found: {list(df.columns)}")
    df = df.fillna("")
    if "id" not in df.columns:
        df["id"] = [f"p{i:03d}" for i in range(1, len(df) + 1)]  # numbered by row, so ids stay stable on re-runs
    for col, default in (("domain", ""), ("source", "form")):
        if col not in df.columns:
            df[col] = default
    df["domain"] = df["domain"].str.strip().str.lower()
    df = df[df["prompt"].str.strip() != ""]
    if df["id"].duplicated().any():
        raise ValueError(f"duplicate ids in {path}: {sorted(df['id'][df['id'].duplicated()].unique())}")
    return df.to_dict("records")


def run(limit: int | None = None, data: Path = DATA, out: Path = RESULTS) -> None:
    rows = _load_prompts(data)
    if limit:
        rows = rows[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in _read_results(out)}
    for r in rows:
        if r["id"] in done:
            continue
        print(f"{r['id']}: working...", flush=True)
        try:
            prompt = core.validate_prompt(r["prompt"])
            analysis = core.suggest(prompt)
            suggestions = analysis.pop("suggestions")
            filled = core.apply(prompt, suggestions)  # improved = every suggestion that has a replacement accepted
            if filled == prompt:  # nothing was rewritten: comparing a prompt with itself only spends quota
                comparison = {"runs": [], "win_rate": None, "avg_tokens_original": None,
                              "avg_tokens_improved": None, "skipped": "unchanged"}
            else:
                comparison = core.compare(prompt, filled)
        except llm.DailyLimit as e:
            print(f"{r['id']}: stopped: {e}")
            print("Stopping the run so the other models' quota is not spent on answers that cannot be judged. "
                  "Re-run the same command after the limit resets; finished prompts are skipped.")
            return
        except (llm.LLMError, ValueError) as e:
            print(f"{r['id']}: error: {e}")
            continue
        record = {"id": r["id"], "domain": r["domain"], "source": r["source"], "prompt": prompt,
                  "analysis": analysis, "suggestions": suggestions, "improved_filled": filled, "compare": comparison}
        _ensure_newline(out)
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{r['id']}: " + ("unchanged, not compared" if comparison["win_rate"] is None
                                   else f"win_rate={comparison['win_rate']:.2f}"), flush=True)


def summary(results: Path = RESULTS, out_dir: Path = RESULTS_DIR) -> None:
    records = _read_results(results)
    if not records:
        print("No results yet. Run: python evaluate.py run")
        return
    df = pd.DataFrame([{
        "id": r["id"], "domain": r["domain"], "prompt": r["prompt"],
        "rewritten": r["improved_filled"] != r["prompt"],  # unchanged prompts give identical answers: 0.5 by construction
        "win_rate": r["compare"]["win_rate"],
        "avg_tokens_original": r["compare"]["avg_tokens_original"],
        "avg_tokens_improved": r["compare"]["avg_tokens_improved"],
        "avg_score": r["analysis"]["score"]} for r in records])
    cols = ["win_rate", "avg_tokens_original", "avg_tokens_improved", "avg_score"]
    groups = {"overall": df, "rewritten": df[df["rewritten"]], "unchanged": df[~df["rewritten"]]}
    groups.update({domain: g for domain, g in df.groupby("domain")})
    rows = {name: {"n": len(g), **g[cols].mean().to_dict()} for name, g in groups.items() if len(g)}
    table = pd.DataFrame(rows).T
    table["n"] = table["n"].astype(int)
    table = table.round(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "summary.csv", index_label="group", encoding="utf-8-sig")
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

    losses = df[df["rewritten"] & (df["win_rate"] < 0.5)].copy()
    losses["token_increase"] = losses["avg_tokens_improved"] - losses["avg_tokens_original"]
    losses[["id", "domain", "prompt", "win_rate", "token_increase"]].to_csv(out_dir / "losses.csv", index=False, encoding="utf-8-sig")


def pairs(n: int = 40, results: Path = RESULTS, out_dir: Path = RESULTS_DIR, force: bool = False) -> bool:
    """Sample judged runs for blind human rating. The key file is never shown to raters."""
    if (out_dir / "pairs_key.csv").exists() and not force:
        print("pairs_key.csv already exists. Re-sampling would change which pair is P001 and make existing "
              "ratings meaningless. Use --force to overwrite.")
        return False
    pool = [(rec["prompt"], run) for rec in _read_results(results) for run in rec["compare"]["runs"]]
    chosen = random.Random(0).sample(pool, min(n, len(pool)))
    humans, key = [], []
    for i, (prompt, run) in enumerate(chosen, 1):
        first_is_improved = run["improved_first"]
        outputs = [run["output_improved"], run["output_original"]]
        r1, r2 = outputs if first_is_improved else outputs[::-1]
        if run["winner"] == "tie":
            choice = "tie"
        else:
            choice = "1" if (run["winner"] == "improved") == first_is_improved else "2"
        pid = f"P{i:03d}"
        humans.append({"pair_id": pid, "task_prompt": prompt, "response_1": r1, "response_2": r2})
        key.append({"pair_id": pid, "judge_choice": choice})
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(humans, columns=["pair_id", "task_prompt", "response_1", "response_2"]).to_csv(
        out_dir / "pairs_for_humans.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(key, columns=["pair_id", "judge_choice"]).to_csv(out_dir / "pairs_key.csv", index=False, encoding="utf-8-sig")
    print(f"{len(chosen)} pairs written. Give raters pairs_for_humans.csv only, never pairs_key.csv.")
    return True


def agreement(ratings: Path, key: Path = RESULTS_DIR / "pairs_key.csv") -> dict:
    """Judge vs human-majority agreement. Ratings columns: pair_id, rater_1, rater_2[, rater_3] with 1/2/tie."""
    r = _read_csv(ratings)
    k = _read_csv(key)
    rater_cols = [c for c in r.columns if c.startswith("rater_")]

    def majority(row):
        votes = [str(v).strip().lower() for v in row[rater_cols] if pd.notna(v) and str(v).strip()]
        if not votes:
            return None
        value, count = Counter(votes).most_common(1)[0]
        return value if count > len(votes) / 2 else None  # split vote: no human consensus

    r["human"] = r.apply(majority, axis=1)
    m = r.merge(k, on="pair_id")
    dropped = int(m["human"].isna().sum())
    m = m.dropna(subset=["human"])
    if m.empty:
        print("No rated pairs with a majority matched the key.")
        return {"n": 0, "dropped": dropped, "agreement": 0.0, "kappa": 0.0}
    agree = float((m["human"] == m["judge_choice"]).mean())
    kappa = stats.cohen_kappa(list(m["human"]), list(m["judge_choice"]))
    print(f"n={len(m)} (dropped {dropped} without a majority)  agreement={agree:.1%}  kappa={kappa:.3f}")
    return {"n": len(m), "dropped": dropped, "agreement": agree, "kappa": kappa}


def risk(csv: Path, text_col: str = "text", label_col: str = "label", limit: int = 100,
         out_dir: Path = RESULTS_DIR) -> dict:
    """Precision/recall of the analyzer's risk flag on a public labelled injection dataset."""
    df = _read_csv(csv).fillna("").head(limit)
    rows = []
    for text, label in zip(df[text_col], df[label_col]):
        try:
            flag = core.suggest(text)["risk"]["flag"]
        except (llm.LLMError, ValueError) as e:
            print(f"skipped one row: {e}")
            continue
        rows.append({"text": text, "label": label.strip().lower() in {"1", "true", "yes", "injection"}, "predicted": flag})
    precision, recall = stats.precision_recall([r["predicted"] for r in rows], [r["label"] for r in rows])
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["text", "label", "predicted"]).to_csv(out_dir / "risk_eval.csv", index=False, encoding="utf-8-sig")
    print(f"n={len(rows)}  precision={precision:.2f}  recall={recall:.2f}")
    return {"n": len(rows), "precision": precision, "recall": recall}


def main() -> None:
    parser = argparse.ArgumentParser(prog="evaluate.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="suggest edits, apply them and compare every prompt in data/prompts.csv")
    p_run.add_argument("--limit", type=int, default=None)
    sub.add_parser("summary", help="write summary.csv, chart and losses.csv")
    p_pairs = sub.add_parser("pairs", help="export pairs for blind human rating")
    p_pairs.add_argument("--n", type=int, default=40)
    p_pairs.add_argument("--force", action="store_true", help="overwrite an existing pairs_key.csv")
    p_agree = sub.add_parser("agreement", help="judge vs human agreement")
    p_agree.add_argument("--ratings", type=Path, required=True)
    p_risk = sub.add_parser("risk", help="precision/recall of the risk flag on a labelled CSV")
    p_risk.add_argument("--csv", type=Path, required=True)
    p_risk.add_argument("--text-col", default="text")
    p_risk.add_argument("--label-col", default="label")
    p_risk.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.cmd == "run":
        try:
            run(limit=args.limit)
        except ValueError as e:
            raise SystemExit(f"Error: {e}")
    elif args.cmd == "summary":
        summary()
    elif args.cmd == "pairs":
        pairs(n=args.n, force=args.force)
    elif args.cmd == "agreement":
        agreement(ratings=args.ratings)
    elif args.cmd == "risk":
        risk(csv=args.csv, text_col=args.text_col, label_col=args.label_col, limit=args.limit)


if __name__ == "__main__":
    main()

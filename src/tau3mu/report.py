"""Store all numbers in reports/metrics.json and build the README tables from that file."""

import json
import re
from pathlib import Path

from tau3mu.metrics import CVM_LIMIT, KS_LIMIT

METRICS_PATH = Path("reports/metrics.json")
README_PATH = Path("README.md")
DATA_NOTES_PATH = Path("docs/DATA.md")


def read_metrics() -> dict:
    """Return the contents of metrics.json, or an empty dictionary if there is no file yet."""
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def round_floats(value: object) -> object:
    """Round all floats in nested lists and dictionaries to 6 decimal places."""
    if isinstance(value, dict):
        return {key: round_floats(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [round_floats(item) for item in value]
    if isinstance(value, float):
        return round(float(value), 6)
    return value


def update_metrics(section: str, values: object) -> None:
    """Replace one section of metrics.json and leave the others as they are."""
    metrics = read_metrics()
    metrics[section] = round_floats(values)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def table(header: list[str], rows: list[list[str]]) -> str:
    """Return a Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def format_interval(entry: dict[str, float], digits: int) -> str:
    """Return a value with its 95% interval, for example ``0.977 [0.975, 0.979]``."""
    # Adding 0.0 turns a rounded "-0.0" into "0.0".
    numbers = [round(entry[key], digits) + 0.0 for key in ("value", "low", "high")]
    value, low, high = (f"{number:.{digits}f}" for number in numbers)
    return f"{value} [{low}, {high}]"


def results_block(metrics: dict) -> str:
    """Return the table with the results of the final model."""
    final = metrics["final"]
    seeds = final["seeds"]

    def spread(name: str, digits: int) -> str:
        """Return mean and standard deviation over the seeds."""
        return f"{seeds[name]['mean']:.{digits}f} ± {seeds[name]['std']:.{digits}f}"

    def verdict(entry: dict[str, float], limit: float) -> str:
        """Return whether the value is below the limit."""
        return f"< {limit}: {'passed' if entry['value'] < limit else 'FAILED'}"

    ks, cvm = final["ks"], final["cvm"]
    rows = [
        [
            "Weighted AUC, out-of-fold",
            format_interval(final["weighted_auc"], 4),
            spread("weighted_auc", 4),
            "no target",
        ],
        [
            "Agreement, KS distance",
            format_interval(ks, 3),
            spread("ks", 3),
            verdict(ks, KS_LIMIT),
        ],
        [
            "Mass correlation, Cramér-von Mises",
            format_interval(cvm, 5),
            spread("cvm", 5),
            verdict(cvm, CVM_LIMIT),
        ],
    ]
    for point in final["working_points"]:
        percent = round(100 * point["signal_efficiency"])
        rows.append(
            [
                f"Efficiency real data / simulation, at {percent}% signal efficiency",
                format_interval(point["ratio"], 3),
                "",
                "1 is ideal",
            ]
        )
    return table(["Quantity", "Value [95% CI]", "Five seeds, mean ± std", "Requirement"], rows)


def ablation_block(metrics: dict) -> str:
    """Return the ablation table."""
    rows = []
    for row in metrics["ablation"]:
        rows.append(
            [
                row["name"],
                str(row["n_features"]),
                f"{row['weighted_auc']:.4f}",
                f"{row['weighted_auc_all_events']:.4f}",
                f"{row['ks']:.3f}",
                f"{row['ks_other_half']:.3f}",
                f"{row['cvm']:.5f}",
                "yes" if row["passes"] else "no",
            ]
        )
    header = [
        "Model",
        "Features",
        "Weighted AUC",
        "Weighted AUC, all events",
        "KS",
        "KS, other half",
        "CvM",
        "Passes both",
    ]
    return table(header, rows)


def pass_rate_table(points: list[dict]) -> str:
    """Return the share of background events passing a cut, in three mass regions."""
    rows = []
    for point in points:
        rates = point["pass_rate_by_mass"]
        cells = [format_interval(rates[name], 3) for name in ("below", "window", "above")]
        rows.append([f"{round(100 * point['signal_efficiency'])}%", *cells])
    header = ["Signal efficiency", "1600-1750 MeV", "1750-1800 MeV", "1800-1950 MeV"]
    return table(header, rows)


def join_with_and(items: list[str]) -> str:
    """Return the items as a list in a sentence, for example ``a, b and c``."""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def mass_block(metrics: dict) -> str:
    """Return the tilt of the mass spectrum after cuts, and where it comes from."""
    points = metrics["final"]["working_points"]
    tilt = metrics["mass_tilt"]
    without = tilt["without_top_feature"]
    top = tilt["by_feature"][:3]

    def percents(entries: list[dict], region: str) -> str:
        """Return the pass rates in one mass region as percentages."""
        values = [100 * entry["pass_rate_by_mass"][region]["value"] for entry in entries]
        return join_with_and([f"{value:.1f}%" for value in values])

    efficiencies = join_with_and(
        [f"{round(100 * point['signal_efficiency'])}%" for point in points]
    )
    parts = join_with_and([f"`{entry['feature']}` {entry['gap']:.3f}" for entry in top])
    share = 100 * top[0]["gap"] / tilt["log_odds_gap"]
    sidebands = tilt["training_background"]
    final_auc = metrics["final"]["weighted_auc"]["value"]
    return "\n".join(
        [
            pass_rate_table(points),
            "",
            f"On average, the final model gives background at 1600-1750 MeV a log-odds that is "
            f"{tilt['log_odds_gap']:.3f} higher than at 1800-1950 MeV. SHAP values split this "
            f"gap by feature. The three largest parts are {parts}, so `{top[0]['feature']}` "
            f"alone gives {share:.0f}% of the gap.",
            "",
            f"The training background has the same tilt. Out of fold, the cuts at {efficiencies} "
            f"signal efficiency keep {percents(sidebands, 'below')} of its events below 1750 MeV, "
            f"and {percents(sidebands, 'above')} of its events above 1800 MeV.",
            "",
            f"Without `{without['feature']}`, the model has a weighted AUC of "
            f"{without['weighted_auc']:.4f} instead of {final_auc:.4f}, "
            f"KS {without['ks']:.3f} and CvM {without['cvm']:.5f}. Share of background that "
            f"passes its cuts:",
            "",
            pass_rate_table(without["working_points"]),
        ]
    )


def features_block(metrics: dict) -> str:
    """Return the sentences about the choice of features."""
    selection = metrics["selection"]
    shortcut = metrics["data"]["mass_from_other_columns"]

    def as_code(names: list[str]) -> str:
        """Return the names as inline code, separated by commas."""
        return ", ".join(f"`{name}`" for name in names)

    trials = []
    for trial in selection["engineered_trials"]:
        if not trial["tried"]:
            trials.append([trial["group"], "none", "", "no: badly simulated themselves"])
            continue
        if trial["kept"]:
            decision = "yes"
        elif not trial["better"]:
            decision = "no: gain not significant"
        elif not trial["passes"]:
            decision = "no: fails a check"
        else:
            decision = f"no: computed from badly simulated {as_code(trial['bad_sources'])}"
        gain = format_interval(trial["gain"], 4)
        trials.append([trial["group"], as_code(trial["tried"]), gain, decision])
    dropped, used = selection["dropped"], selection["final_features"]
    parts = [
        f"- Limit on the KS distance of a single feature: {selection['feature_ks_limit']}",
        f"- Dropped as badly simulated ({len(dropped)}): {as_code(dropped)}",
        f"- Used by the final model ({len(used)}): {as_code(used)}",
        f"- Trees in the final model: {selection['n_trees']}",
        f"- Momentum x lifetime / flight distance has a correlation of "
        f"{shortcut['correlation']:.3f} with the mass in `check_correlation.csv`",
        "",
        table(["Engineered group", "Tried", "Gain in weighted AUC [95% CI]", "Kept"], trials),
    ]
    return "\n".join(parts)


def files_block(metrics: dict) -> str:
    """Return the table of the competition files."""
    rows = []
    for name, entry in metrics["data"]["files"].items():
        counts = [
            f"{entry[key]:,}" if key in entry else "no label" for key in ("signal_0", "signal_1")
        ]
        rows.append([f"`{name}.csv`", f"{entry['rows']:,}", str(entry["columns"]), *counts])
    share = 100 * metrics["data"]["negative_weight_share"]
    files = table(["File", "Rows", "Columns", "`signal = 0`", "`signal = 1`"], rows)
    return (
        f"{files}\n\n"
        f"{metrics['data']['evaluated_events']:,} training events have `min_ANNmuon > 0.4`. "
        f"{share:.0f}% of the real events in `check_agreement.csv` have a negative weight."
    )


README_BLOCKS = {
    "results": results_block,
    "ablation": ablation_block,
    "features": features_block,
    "mass": mass_block,
}
DATA_NOTES_BLOCKS = {"files": files_block}


def replace_block(text: str, name: str, content: str) -> str:
    """Replace everything between the start and end markers of a block."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text or end not in text:
        raise ValueError(f"The markers of the block '{name}' are missing.")
    pattern = re.escape(start) + ".*?" + re.escape(end)
    return re.sub(pattern, lambda _: f"{start}\n{content}\n{end}", text, flags=re.DOTALL)


def fill_blocks(text: str, blocks: dict, metrics: dict) -> str:
    """Return the text with all its generated blocks up to date."""
    for name, build in blocks.items():
        text = replace_block(text, name, build(metrics))
    return text


def write_blocks() -> None:
    """Update the generated blocks in the README and in docs/DATA.md."""
    metrics = read_metrics()
    for path, blocks in ((README_PATH, README_BLOCKS), (DATA_NOTES_PATH, DATA_NOTES_BLOCKS)):
        text = path.read_text(encoding="utf-8")
        path.write_text(fill_blocks(text, blocks, metrics), encoding="utf-8")
        print(f"Updated {path}.")

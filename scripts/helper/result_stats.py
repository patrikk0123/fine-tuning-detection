"""Stats of the dataset runs (results/run_dataset_*.json). Newest run of a pair wins."""

import json
import re
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Optional

import cyclopts
import yaml

from fine_tuning_detection.common.cli import RESULTS_DIR
from fine_tuning_detection.model_provenance.result import MIN_DISTINCT_TOKEN_SHARE

app = cyclopts.App(help=__doc__)

DATASET = Path("data/models.yaml")

TIERS = ("short", "long", "large", "all")

HIGH_SIMILARITY = 0.9

type Pair = tuple[str, str]


# Dataset


class Dataset:
    """From dataset."""

    def __init__(self, path: Path = DATASET) -> None:
        data = yaml.safe_load(path.read_text())
        pairs = (
            data["origin_tracer"] + data["model_provenance"] + data["model_similarity"]
        )
        self.models = {model["repo"]: model for model in data["models"]}

        # every note about a child, from all methods
        self.notes: dict[str, str] = defaultdict(str)
        for pair in pairs:
            self.notes[pair["child"]] += f" {pair.get('note') or ''}"

        # rank - from notes or OT pairs
        self.ranks: dict[str, int] = {}
        for child, notes in self.notes.items():
            if match := re.search(r"[LD]oRA r(\d+)", notes):
                self.ranks[child] = int(match[1])
        for pair in data["origin_tracer"]:
            if pair.get("rank"):
                self.ranks[pair["child"]] = pair["rank"]

        # (child, ancestor)
        self.derived = {(m["repo"], m["base"]) for m in data["models"] if m.get("base")}
        self.derived |= {(p["child"], p["base"]) for p in pairs if p.get("derived")}

    def ancestors(self, repo: str) -> set[str]:
        return {ancestor for child, ancestor in self.derived if child == repo}

    def between(self, child: str, grandparent: str) -> list[str]:
        return [m for m in self.ancestors(child) if grandparent in self.ancestors(m)]

    def relation(self, child: str, base: str) -> str:
        """parent, grandparent, sibling, same arch, other arch"""
        if base in self.ancestors(child):
            return "grandparent" if self.between(child, base) else "parent"
        if self.ancestors(child) & self.ancestors(base):
            return "sibling"
        same_arch = self.models[child]["arch"] == self.models[base]["arch"]
        return "same arch" if same_arch else "other arch"

    def kind(self, repo: str) -> str:
        """model, adapter, dora, or merged"""
        if "DoRA" in self.notes[repo]:
            return "dora"
        if self.models[repo]["kind"] == "model" and repo in self.ranks:
            return "merged"
        return self.models[repo]["kind"]

    def label(self, repo: str) -> str:
        """kind + LoRA rank + precision, e.g. merged r16 bf16."""
        label = self.kind(repo)
        if repo in self.ranks:
            label += f" r{self.ranks[repo]}"
        if precision := re.search(r"bf16|fp16|fp32", self.notes[repo]):
            label += f" {precision[0]}"
        return label


# Result files


class Run:
    """One pair of a result file."""

    def __init__(self, item: dict, config: dict, dataset: Dataset) -> None:
        self.entry: dict[str, Any] = item["entry"]
        self.result: dict[str, Any] = item["result"]
        self.ok: Optional[bool] = item["ok"]
        self.config: dict[str, Any] = config
        self.child, self.base = self.entry["child"], self.entry["base"]
        self.pair = (self.child, self.base)
        self.tier = self.entry["tier"]
        self.kind = dataset.kind(self.child)
        self.label = dataset.label(self.child)
        self.relation = dataset.relation(self.child, self.base)
        self.rank = dataset.ranks.get(self.child)

    @property
    def seconds(self) -> float:
        started = datetime.fromisoformat(self.result["started"])
        finished = datetime.fromisoformat(self.result["finished"])
        return (finished - started).total_seconds()


def load_runs(method: str, dataset: Dataset) -> list[Run]:
    """Runs of all result files of a method. The newest run of a pair wins."""
    files = [
        file
        for tier in TIERS
        for file in RESULTS_DIR.glob(f"run_dataset_{method}_{tier}_*.json")
    ]

    runs: dict[Pair, Run] = {}
    for file in sorted(files, key=lambda file: file.stem.split("_")[-1]):  # by time
        print(f"# {file}")
        data = json.loads(file.read_text())
        for item in data["runs"]:
            if "started" not in item["result"]:
                print(f"# skipped, failed: {item['entry']['child']}")
                continue
            run = Run(item, data["config"], dataset)
            runs[run.pair] = run

    print()

    return list(runs.values())


def group(runs: list[Run], key: Callable[[Run], Any]) -> dict[Any, list[Run]]:
    """Runs grouped by a key, in the order the keys first appear."""
    groups: dict[Any, list[Run]] = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)

    return groups


# Printing


def short(repo: str) -> str:
    """Repo id without the org."""
    return repo.split("/")[-1]


def number(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.3f}"


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def spread(values: list[float], fmt: str = ".3f") -> str:
    """Count, minimum, median, and maximum."""
    if not values:
        return "n= 0"

    numbers = [f"{value:{fmt}}" for value in (min(values), median(values), max(values))]
    return f"n={len(values):2}  min {numbers[0]}  median {numbers[1]}  max {numbers[2]}"


def counts(runs: list[Run], key: Callable[[Run], Any]) -> str:
    """Counts of runs per key, e.g. "short (41), long (11)"."""
    groups = group(runs, key)
    return ", ".join(f"{name} ({len(members)})" for name, members in groups.items())


def share(runs: list[Run], condition: Callable[[Run], bool]) -> str:
    """How many runs meet a condition, e.g. "42/45"."""
    return f"{sum(1 for run in runs if condition(run))}/{len(runs)}"


def duration(seconds: float) -> str:
    hours, rest = divmod(round(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:2}h {minutes:02d}m" if hours else f"{minutes:2}m {seconds:02d}s"


def print_times(runs: list[Run], title: str = "run time") -> None:
    if not runs:
        return

    print(f"\n{title}")
    by_tier = group(runs, lambda run: run.tier) | {"all": runs}
    for tier, members in by_tier.items():
        times = [run.seconds for run in members]
        total, longest = duration(sum(times)), duration(max(times))
        print(
            f"  {tier:<5}  {len(times):>2} pairs  total {total}  max per pair {longest}"
        )


def print_table(runs: list[Run], columns: dict[str, Callable[[Run], object]]) -> None:
    pair = {
        "child": lambda run: run.child,
        "base": lambda run: short(run.base),
        "kind": lambda run: run.label,
        "relation": lambda run: run.relation,
    }
    columns = pair | columns

    header = list(columns)
    rows = [header]

    for run in runs:
        rows.append([str(column(run)) for column in columns.values()])

    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]

    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row, widths)]
        print("  ".join(cells).rstrip())

    print()


# Model Similarity


def similarity(run: Run) -> float:
    return run.result["mean_similarity"]


def layers(run: Run) -> list[float]:
    """Similarity of each layer."""
    values = run.result["layer_similarities"]
    return [values[layer] for layer in sorted(values, key=int)]


def first_dissimilar_layer(run: Run) -> object:
    low = [index for index, value in enumerate(layers(run)) if value < HIGH_SIMILARITY]
    return low[0] if low else "-"


@app.command
def sim() -> None:
    """Model Similarity stats."""
    dataset = Dataset()
    runs = load_runs("similarity", dataset)
    similarity_of = {run.pair: similarity(run) for run in runs}

    print_table(
        runs,
        {
            "layers": lambda run: len(layers(run)),
            "mean": lambda run: f"{similarity(run):.3f}",
            "min": lambda run: f"{min(layers(run)):.3f}",
            "lowest layer": lambda run: layers(run).index(min(layers(run))),
            f"first < {HIGH_SIMILARITY}": first_dissimilar_layer,
        },
    )

    print("mean similarity by relation")
    for relation, members in group(runs, lambda run: run.relation).items():
        print(f"  {relation:<12} {spread([similarity(run) for run in members])}")

    print(f"\nmean similarity to parent by kind (high >= {HIGH_SIMILARITY})")
    parents = [run for run in runs if run.relation == "parent"]
    for kind, members in group(parents, lambda run: run.kind).items():
        high = share(members, lambda run: similarity(run) >= HIGH_SIMILARITY)
        print(
            f"  {kind:<8} {spread([similarity(run) for run in members])}  high {high}"
        )

    print(
        "\ngrandchildren: similarity to the grandparent, and of their parent to grandparent"
    )
    for run in runs:
        if run.relation == "grandparent":
            parent = dataset.between(run.child, run.base)[0]
            parent_similarity = number(similarity_of.get((parent, run.base)))
            print(
                f"  {run.child}:  grandparent {similarity(run):.3f}, parent {parent_similarity}"
            )

    print("\nsiblings: similarity to the sibling, and to the parent")
    for run in runs:
        if run.relation == "sibling":
            parent = (dataset.ancestors(run.child) & dataset.ancestors(run.base)).pop()
            parent_similarity = number(similarity_of.get((run.child, parent)))
            print(
                f"  {run.child}:  sibling {similarity(run):.3f}, parent {parent_similarity}"
            )

    print_times(runs)


# Origin Tracer


def estimated_rank(run: Run) -> int:
    return run.result["estimated_rank"]


def expected_rank(run: Run, variant: str) -> str:
    """Rank the variant should estimate: exact, double, none (1), or undefined (-)."""
    expectation = run.entry["expect"][variant]
    if expectation == "none":
        return "1"
    if expectation == "undefined":
        return "-"

    rank = run.entry["rank"]
    return str(rank if expectation == "exact" else 2 * rank)


def estimate(run: Optional[Run]) -> str:
    """Estimated rank ± variation over the selected layers, NO if wrong."""
    if run is None:
        return ""

    wrong = " NO" if run.ok is False else ""
    return f"{estimated_rank(run)} ±{run.result['rank_variation']}{wrong}"


def print_variant(variant: str, runs: list[Run]) -> None:
    scored = [run for run in runs if run.ok is not None]
    no_update = [run for run in runs if run.entry["expect"][variant] == "none"]
    found_none = share(no_update, lambda run: estimated_rank(run) == 1)
    disagree = share(runs, lambda run: run.result["rank_variation"] > 0)

    print(f"\n{variant}: {len(runs)} pairs")
    print(f"  correct rank: {share(scored, lambda run: run.ok)}")
    print(f"  rank 1 where no low-rank update is expected: {found_none}")
    print(f"  selected layers disagree: {disagree}")

    for run in scored:
        if not run.ok:
            expected = expected_rank(run, variant)
            print(
                f"  wrong: {run.child}, expected {expected}, got {estimated_rank(run)}"
            )

    print_times(runs, f"{variant} run time")


def print_reconstruction(runs: list[Run]) -> None:
    """Layers of the full variant whose reconstruction error is above the maximum."""
    failed = sharper = in_ranked_pairs = with_expected_rank = 0
    depth = [0] * 10  # failed layers per 1/10 of the layers

    for run in runs:
        errors = run.result["reconstruction_error"]
        peaks = run.result["layer_peaks"]
        selected = [peaks[str(layer)] for layer, _ in run.result["top_layers"]]
        expected = expected_rank(run, "full")

        for layer, error in errors.items():
            if error <= run.config["recon_max_error"]:
                continue

            failed += 1

            depth[int(layer) * 10 // len(errors)] += 1

            if peaks[layer] > min(selected):
                sharper += 1

            if expected not in ("-", "1"):
                in_ranked_pairs += 1
                with_expected_rank += str(run.result["layer_ranks"][layer]) == expected

    print(f"\nfull: layers above the max. reconstruction error: {failed}")
    print(
        f"  by layer position, in 1/10 from first to last: {' '.join(map(str, depth))}"
    )
    print(f"  sharper drop than a selected layer: {sharper}")
    print(f"  in pairs with a rank to find: {in_ranked_pairs}")
    print(f"  estimating the expected rank: {with_expected_rank}")


@app.command
def ot(obfuscated: bool = False) -> None:
    """Origin Tracer stats.

    Parameters
    ----------
    obfuscated : bool
        Read the runs on obfuscated children, and compare them with the plain ones.
    """
    dataset = Dataset()
    suffix = "_obfuscated" if obfuscated else ""
    fast = {run.pair: run for run in load_runs(f"ot-fast{suffix}", dataset)}
    full = {run.pair: run for run in load_runs(f"ot-full{suffix}", dataset)}
    runs = list((fast | full).values())

    print_table(
        runs,
        {
            "tier": lambda run: run.tier,
            "exp fast": lambda run: expected_rank(run, "fast"),
            "fast": lambda run: estimate(fast.get(run.pair)),
            "exp full": lambda run: expected_rank(run, "full"),
            "full": lambda run: estimate(full.get(run.pair)),
        },
    )

    ranked = sorted((run for run in runs if run.rank), key=lambda run: run.rank)
    print(f"pairs {len(runs)}: {counts(runs, lambda run: run.tier)}")
    print(f"bases {len({run.base for run in runs})}")
    print(f"children: {counts(runs, lambda run: run.kind)}")
    print(
        f"with a LoRA rank {len(ranked)}: {counts(ranked, lambda run: f'r{run.rank}')}"
    )

    print_variant("fast", list(fast.values()))
    print_variant("full", list(full.values()))
    print_reconstruction(list(full.values()))

    if obfuscated:
        print()
        for variant, variant_runs in (("fast", fast), ("full", full)):
            plain = {run.pair: run for run in load_runs(f"ot-{variant}", dataset)}
            both = [run for run in variant_runs.values() if run.pair in plain]
            same = share(
                both, lambda r: estimated_rank(r) == estimated_rank(plain[r.pair])
            )
            print(f"{variant}: same rank as without obfuscation {same}")


# Model Provenance Testing


def detected(run: Run) -> bool:
    return run.result["is_base"]


def agreement(run: Run) -> float:
    return run.result["base_agreement"]


def closest_control(run: Run) -> tuple[str, float]:
    agreements = run.result["control_agreements"]
    control = max(agreements, key=agreements.get)
    return control, agreements[control]


def margin(run: Run) -> float:
    return agreement(run) - closest_control(run)[1]


def agreements_text(run: Run) -> str:
    control, control_agreement = closest_control(run)
    return (
        f"{run.child} vs {short(run.base)}: mu {percent(agreement(run))}, "
        f"{short(control)} {percent(control_agreement)}"
    )


@app.command
def mpt() -> None:
    """MPT stats."""
    runs = load_runs("mpt", Dataset())
    derived = [run for run in runs if run.entry["derived"]]
    not_derived = [run for run in runs if not run.entry["derived"]]

    print_table(
        runs,
        {
            "derived": lambda run: run.entry["derived"],
            "got": detected,
            "ok": lambda run: "" if run.ok else "NO",
            "mu %": lambda run: percent(agreement(run)),
            "max mu_i %": lambda run: percent(closest_control(run)[1]),
            "closest control": lambda run: short(closest_control(run)[0]),
            "distinct": lambda run: run.result["distinct_tokens"]["child"],
        },
    )

    print(f"correct: {share(runs, lambda run: run.ok)}")
    print(f"derived, reported as derived: {share(derived, detected)}")
    print(f"not derived, reported as derived: {share(not_derived, detected)}")

    print("\nreported as derived, by relation")
    for relation, members in group(runs, lambda run: run.relation).items():
        print(f"  {relation:<12} {share(members, detected)}")

    print(
        "\nderived pairs by kind: how many detected, then mu and margin (%) of those detected"
    )
    print("(margin is mu - max mu_i)")
    for kind, members in group(derived, lambda run: run.kind).items():
        found = [run for run in members if detected(run)]
        print(f"  {kind:<8} {share(members, detected)}")
        print(f"    mu      {spread([100 * agreement(run) for run in found], '.1f')}")
        print(f"    margin  {spread([100 * margin(run) for run in found], '.1f')}")
    lora = [run for run in derived if run.kind != "model"]
    above = share(lora, lambda run: agreement(run) > 0.8)
    print(f"  adapters, DoRA, and merged with mu > 80%: {above}")

    children = list({run.child: run for run in derived}.values())
    ranked = sorted((run for run in children if run.rank), key=lambda run: run.rank)
    print(f"\nderived children {len(children)}, bases {len({r.base for r in derived})}")
    print(f"LoRA ranks: {counts(ranked, lambda run: f'r{run.rank}')}")

    print("\nmissed")
    for run in derived:
        if not detected(run):
            print(f"  {agreements_text(run)}")

    closer = share(not_derived, lambda run: margin(run) < 0)
    print(f"\nnot derived, closer to a control than to the base: {closer}")
    for run in not_derived:
        if margin(run) >= 0:
            p_value = run.result["p_values"][closest_control(run)[0]]
            print(f"  closer to the base: {agreements_text(run)}, p {p_value:.3g}")

    print("\ndegenerate children (too few distinct first tokens)")
    for run in runs:
        distinct = run.result["distinct_tokens"]["child"]
        prompts = run.result["num_prompts"]
        if distinct < MIN_DISTINCT_TOKEN_SHARE * prompts:
            print(f"  {run.child}: {distinct} of {prompts} prompts")

    print_times(runs)


# Methods combined


def print_row(name: str, condition: Callable[[Run], bool], runs: list[Run]) -> None:
    missed = [run for run in runs if not detected(run)]
    print(f"{name:<30}{share(runs, condition):<10}{share(missed, condition)}")


@app.command
def combo() -> None:
    """Results of the all methods combined."""
    dataset = Dataset()

    derived = [run for run in load_runs("mpt", dataset) if run.entry["derived"]]
    similarity_of = {r.pair: similarity(r) for r in load_runs("similarity", dataset)}
    fast = {run.pair: run for run in load_runs("ot-fast", dataset)}
    full = {run.pair: run for run in load_runs("ot-full", dataset)}

    def traced(run: Run) -> list[Run]:
        return [variant[run.pair] for variant in (fast, full) if run.pair in variant]

    def similar(run: Run) -> bool:
        return similarity_of.get(run.pair, 0) >= HIGH_SIMILARITY

    def low_rank(run: Run) -> bool:
        return any(estimated_rank(r) > 1 for r in traced(run))

    def exact_rank(run: Run) -> bool:
        return any(r.ok is True for r in traced(run))

    print_table(
        derived,
        {
            "MPT": lambda run: "yes" if detected(run) else "NO",
            "sim mean": lambda run: number(similarity_of.get(run.pair)),
            "OT fast": lambda run: estimate(fast.get(run.pair)),
            "OT full": lambda run: estimate(full.get(run.pair)),
        },
    )

    ran = [run for run in derived if traced(run)]

    print(f"{'':<30}{'derived':<10}missed by MPT")
    print_row("MPT detected", detected, derived)
    print_row(f"sim mean >= {HIGH_SIMILARITY}", similar, derived)
    print_row("OT low rank (fast or full)", low_rank, ran)
    print_row("OT exact rank (fast or full)", exact_rank, ran)
    print_row("MPT or OT low rank", lambda r: detected(r) or low_rank(r), derived)
    print("(OT rows count only the pairs Origin Tracer ran)")

    print("\ndetected by MPT, but a wrong OT rank")
    for run in derived:
        if detected(run) and any(r.ok is False for r in traced(run)):
            print(f"  {run.child} vs {short(run.base)}")


if __name__ == "__main__":
    app()

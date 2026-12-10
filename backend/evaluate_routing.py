"""Score the offline router against developer-authored query fixtures."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .app.services.query_intents import plan_route

DEFAULT_DATASET = Path(__file__).with_name("tests") / "data" / "multilingual_routing.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    counts = defaultdict(lambda: [0, 0])
    misses = []
    with args.dataset.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            decision = plan_route("auto", row["query"])
            observed = decision.intent, decision.selected_service
            expected = row["intent"], row["service"] or None
            counts[row["language"]][0] += int(observed == expected)
            counts[row["language"]][1] += 1
            if observed != expected:
                misses.append((row["query"], expected, observed))
    total = sum(n for _, n in counts.values())
    if total == 0:
        parser.error("Evaluation dataset has no queries")
    correct = sum(k for k, _ in counts.values())
    print(f"Developer-authored routing fixtures: {correct}/{total} ({correct / total:.1%})")
    for language, (hits, samples) in counts.items():
        print(f"{language}: {hits}/{samples} ({hits / samples:.1%})")
    for query, expected, observed in misses:
        print(f"{query!r}: expected {expected}, got {observed}")


if __name__ == "__main__":
    main()

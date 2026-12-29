"""Count refund events by earlier validation in the same ABCD train conversation."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


def count_refunds(conversations):
    groups = defaultdict(Counter)
    for conversation in conversations:
        seen_validation = False
        for turn in conversation["delexed"]:
            if turn["speaker"] != "action":
                continue
            subflow, _, action, *_ = turn["targets"]
            if action == "validate-purchase":
                seen_validation = True
            elif action == "offer-refund":
                groups[subflow][seen_validation] += 1
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.data, "rt", encoding="utf-8") as source:
        groups = count_refunds(json.load(source)["train"])
    print("subflow\tprior_validation\tno_prior_validation\trefund_events")
    total = Counter()
    for name, counts in sorted(groups.items()):
        total.update(counts)
        print(name, counts[True], counts[False], counts.total(), sep="\t")
    print("TOTAL", total[True], total[False], total.total(), sep="\t")


if __name__ == "__main__":
    main()

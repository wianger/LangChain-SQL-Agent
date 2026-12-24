#!/usr/bin/env python3
"""Evaluate the LangChain SQL Agent on QA benchmarks.

    python evaluate.py                              # 20 questions per dataset
    python evaluate.py --dataset locomo --sample-size 50
    python evaluate.py --full                       # every question
    python evaluate.py --mode per-question          # load only the relevant document
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
from datetime import datetime

import config
from runner import print_report, run_experiment

DATASETS = ["locomo", "syllabusqa", "financebench", "qasper", "clapnq", "hotpotqa"]


async def _run(args: argparse.Namespace) -> None:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    reports = []
    for name in DATASETS if args.dataset == "all" else [args.dataset]:
        report = await run_experiment(
            importlib.import_module(f"run_{name}").DATASET,
            sample_size=None if args.full else args.sample_size,
            verbose=args.verbose,
            mode=args.mode,
        )
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(config.RESULTS_DIR, f"{name}_{stamp}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"[saved] {path}")
        reports.append(report)
    for report in reports:
        print_report(report)


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain SQL Agent Evaluation")
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=config.SMALL_SAMPLE_SIZE,
        help="questions per dataset (default: %(default)s)",
    )
    parser.add_argument(
        "--full", action="store_true", help="run every question, ignoring --sample-size"
    )
    parser.add_argument(
        "--mode",
        choices=["bulk", "per-question"],
        default="bulk",
        help="bulk: load the whole corpus; per-question: load only the related document",
    )
    parser.add_argument("--verbose", action="store_true", help="print agent steps")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    )
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

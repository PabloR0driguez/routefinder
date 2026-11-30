import csv
import os
import pickle
import subprocess
from pathlib import Path
from tempfile import mkdtemp
from datetime import datetime
import torch
from argparse import Namespace

from run_fleet_size_only import main as run_homogeneous
from run_eal_dual import main as run_dual
from run_eal_heterogeneous import main as run_heterogeneous


repo = Path(__file__).resolve().parent
output_root = repo / "results_hypothesis/slack_sweep"
python = repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
checkpoint = (repo / "checkpoints/100/rf-transformer.ckpt").as_posix()   #as_posix() makes a path a string
dataset_root = repo / "generated_datasets/output"


num_instances = 100
batch_size = 4
evaluation_seed = 124
slacks = [0, 1, 2, 3]
variants = ["cvrp", "ovrp", "vrpb", "vrpl", "ovrpb", "ovrpl", "vrpbl", "ovrpbl"]

modes = {
    "homogeneous": run_homogeneous,
    "dual": run_dual,
    "continuous": run_heterogeneous,   }

def main():
    #folder = repo / "results_hypothesis/slack_sweep"
    folder = output_root
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / f"summary_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
    print(f"Saving summaries to: {report_path}", flush=True)

    #Open text file but dont overwrite if already exists(x)
    with report_path.open("x", encoding="utf-8") as report:
        report.write(
            f"Instances per mode/variant: {num_instances} | Evaluation seed: 124\n"
            "Checkpoint: checkpoints/100/rf-transformer.ckpt\n"
            "Masking penalties use only instances solved in both settings.\n\n"
        )

        for mode, runner in modes.items():
            for problem in variants:
                #same saved validation file is reused at every slack level
                dataset = (
                    dataset_root / mode / "val"
                    / f"{problem}_n100_instances1000_fleet100_seed124.npz"
                ).as_posix()


                #for example:
                #\generated_datasets\output\dual\val\vrpb_n100_instances1000_fleet100_seed124.npz
                for slack in slacks:
                    torch.manual_seed(evaluation_seed)
                    print(f"\n{mode} | {problem.upper()} | slack {slack}", flush=True)

                    if mode == "homogeneous":
                        # This runner receives the same options object as its CLI parser.
                        opts = Namespace(
                            checkpoint=checkpoint, datasets=dataset, problem=problem,
                            size=100, device="cuda", fleet_size=100,
                            num_instances=num_instances, batch_size=batch_size,
                            budget_mode="lower_bound", fleet_slack=slack,
                            save_results=False,
                        )
                        results = runner(opts)

                    else:
                        # Dual and heterogeneous already accept named parameters.
                        results = runner(
                            path=checkpoint, datasets=dataset, fleet_size=100,
                            num_instances=num_instances, eval_batch_size=batch_size,
                            budget_mode="lower_bound", fleet_slack=slack,
                            save_results=False,
                        )
                    # Read exact returned metrics instead of parsing printed output.
                    for result in results.values():
                        rate = result["exceedance_rate"]
                        penalty = result["masking_penalty"]
                        rate_text = "n/a" if rate is None else f"{rate:.2%}"
                        penalty_text = "n/a" if penalty is None else f"{penalty:.2%}"
                        budgets = result["fleet_budgets"]
                        summary = (
                            f"{mode} | {problem.upper()} | Slack: {slack} | "
                            f"Instances: {result['instances']} | "
                            f"Budget: {min(budgets)}-{max(budgets)} | "
                            f"Violations: {result['violations']} | Exceed rate: {rate_text} | "
                            f"Failures: constrained {result['constrained_failures']}, "
                            f"unconstrained {result['unconstrained_failures']} | "
                            f"Paired instances: {result['paired_instances']} | "
                            f"Paired masking penalty: {penalty_text}"
                        )
                        report.write(summary + "\n")
                        #keep completed results if a later evaluation fails
                        report.flush()
    print(f"\nSaved summaries to: {report_path}", flush=True)

if __name__ == "__main__":
    main()
"""Measure sensitivity of CVRP50 EAL policies

"""

import argparse
import csv
import hashlib
import io
import json
import math
import time
import zipfile
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import run_cvrp_pilot as pilot
import torch
from generate_cvrp_pilot import ROOT, SPLITS, make_generator, split_path


def read_file(run, name):
    if run.is_dir():
        return (run / name).read_bytes()
    with zipfile.ZipFile(run) as archive:
        return archive.read(name)


def hide_count(layer, inputs):
    # The last three inputs are vehicle count, usable capacity and pending demand.
    context = inputs[0].clone()
    context[..., -3] = 0
    return (context,)


def compare(run, mode):
    args = SimpleNamespace(**json.loads(read_file(run, f"{mode}/config.json")))
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.checkpoint = pilot.ROOT / "checkpoints/50/rf-transformer.ckpt"
    args.data_dir = pilot.ROOT / "generated_datasets/output/dual"

    saved = torch.load(io.BytesIO(read_file(run, f"{mode}/best.pt")),
                       map_location="cpu", weights_only=True)
    policy, _ = pilot.create_policy(args, mode)
    policy.load_state_dict(saved["policy"])
    data = pilot.load_split(args, "val")
    env = pilot.MTVRPEnv(generator=pilot.make_generator(50), enforce_fleet_limit=True,
                        integer_cvrp_loads=True, handle_dead_ends=True, check_solution=False)


    def evaluate():
        rows, _ = pilot.evaluate(policy, env, data, args, "val", saved["epoch"])
        return rows

    print(f"\n{mode} with vehicle count")
    before = evaluate()
    print(f"\n{mode} without vehicle count")
    projection = policy.decoder.context_embedding.project_context
    with projection.register_forward_pre_hook(hide_count):
        after = evaluate()


    for slack in pilot.SLACKS:
        a = [r for r in before if r["slack"] == slack]
        b = [r for r in after if r["slack"] == slack]
        pairs = [(x, y) for x, y in zip(a, b) if x["completed"] and y["completed"]]
        yield {
            "mode": mode, "slack": slack, "instances": len(a),
            "completed_with": sum(r["completed"] for r in a),
            "completed_without": sum(r["completed"] for r in b),
            "unserved_with": mean(r["unserved"] for r in a),
            "unserved_without": mean(r["unserved"] for r in b),
            "paired_n": len(pairs),
            "duration_with": mean(x["duration"] for x, y in pairs) if pairs else None,
            "duration_without": mean(y["duration"] for x, y in pairs) if pairs else None,
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=pilot.ROOT / "results_hypothesis/CVRP50_Pilot_Seed123.zip")
    run = parser.parse_args().run
    output = run.parent / f"{run.stem}_vehicle_count.csv"
    rows = []
    for mode in ("eal_full", "eal_frozen"):
        rows.extend(compare(run, mode))
        pilot.write_rows(output, rows)
    print("Saved", output)
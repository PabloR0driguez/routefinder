
import argparse
import csv
from collections import Counter
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
from pyvrp import Client, Depot, ProblemData, VehicleType, solve
from pyvrp.stop import MaxIterations


ROOT = Path(__file__).resolve().parent
TEST = ROOT / "generated_datasets/output/dual/test/cvrp_n50_instances100_fleet50_seed125.npz"
RESULTS = ROOT / "results_hypothesis"
MODES = ("masking_only", "original", "eal_full", "eal_frozen")
SEED = 123
SCALE = 100_000

#read CVRP50_Pilot_Seed123.zip and get results for each mode, and organize into
#a dictionary
def read_pilot(archive, mode):
    with archive.open(f"{mode}/test_instances.csv") as file:
        rows = list(csv.DictReader(TextIOWrapper(file, encoding="utf-8-sig")))
    index = {(int(r["slack"]), int(r["instance"])): r for r in rows}
    return index

#convert an instance into something pyvrp can solve
def solve_instance(data, i, budget, iterations):
    #we used to have a vehicle pool
    unit = data["capacity_original"][i].item()
    #with np.rint round up to the nearest integer
    demand = np.rint(data["demand_linehaul"][i] * unit).astype(int)
    caps = np.rint(data["vehicle_capacities"][i, :budget] * unit).astype(int)
    speeds = data["vehicle_speeds"][i, :budget]
    fleet = list(zip(caps, speeds))
    types = list(Counter(fleet))

    coords = data["locs"][i].astype(float)
    xy = np.rint(coords * SCALE).astype(int)
    depot = Depot(x=xy[0, 0], y=xy[0, 1])
    clients = [Client(x=x, y=y, delivery=q) for (x, y), q in zip(xy[1:], demand)] #join their locs and demands
    distance = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)

    vehicles, durations = [], []
    #profile is "This vehicle type’s routing profile. Default 0, the first profile"
    for profile, (capacity, speed) in enumerate(types):
        vehicles.append(VehicleType(
            num_available=fleet.count((capacity, speed)), capacity=capacity,
            profile=profile, unit_distance_cost=0, unit_duration_cost=1,
        ))
        durations.append(np.rint(SCALE * distance / speed).astype(np.int64))

    distances = [np.rint(SCALE * distance).astype(np.int64)] * len(types)
    problem = ProblemData(clients, [depot], vehicles, distances, durations)
    result = solve(problem, MaxIterations(iterations), seed=SEED, collect_stats=False)
    if not result.is_feasible():
        return None, None

    #Report duration
    total, used = 0.0, []
    for route in result.best.routes():
        vehicle = types[route.vehicle_type()]
        used.append(vehicle)
        path = [0, *route.visits(), 0]
        #get distances between 2 consecutive nodes and add them up
        #divide by speed vehicle[1]
        total += float(distance[path[:-1], path[1:]].sum()) / vehicle[1]
    # Can these routes use the first k vehicles without skipping any?
    return float(total), Counter(used) == Counter(fleet[:len(used)])

#compare pyvrp against each configuration
def compare(mode, slack, pilot, costs):
    rows = [pilot[slack, i] for i in range(100)] #results for the corresponding slack
    solved = [i for i, row in enumerate(rows) if row["completed"] == "True"] #successfully completed instances
    paired = [i for i in solved if costs[i] is not None]
    rf = mean(float(rows[i]["duration"]) for i in paired) if paired else None
    py = mean(costs[i] for i in paired) if paired else None
    return {
        "mode": mode, "slack": slack, "rf_completed": len(solved),
        "rf_mean_unserved": mean(float(r["unserved"]) for r in rows),
        "pyvrp_completed": 100 - costs.count(None), "pyvrp_no_solution": costs.count(None),
        "paired_n": len(paired), "rf_duration": rf, "pyvrp_duration": py,
        "gap_pct": 100 * (rf / py - 1) if py else None,
    }


def main(iterations):
    #load the existing CVRP50 test dataset
    with np.load(TEST) as file:
        data = dict(file)
    #load checkpint
    with ZipFile(RESULTS / "CVRP50_Pilot_Seed123.zip") as archive:
        models = {mode: read_pilot(archive, mode) for mode in MODES}

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RESULTS / "pyvrp_cvrp50" / f"seed{SEED}_iter{iterations}_{stamp}"
    output.mkdir(parents=True)
    print(f"Saving to {output}", flush=True)
    comparisons = []
    with (output / "instances.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["slack", "instance", "budget", "completed", "duration", "prefix_compatible"])
        for slack in (0, 1, 2):
            costs = []
            for i in range(100):
                #Iterate over the 100 instances for each slack
                budgets = {int(model[slack, i]["budget"]) for model in models.values()}
                if len(budgets) != 1:
                    raise ValueError(f"Budget mismatch at slack {slack}, instance {i}")
                budget = budgets.pop()
                cost, compatible = solve_instance(data, i, budget, iterations)
                costs.append(cost)
                writer.writerow([slack, i, budget, cost is not None, cost, compatible])
            print(f"Slack {slack}: completed {100 - costs.count(None)}/100", flush=True)
            for mode, pilot in models.items():
                comparisons.append(compare(mode, slack, pilot, costs))

    with (output / "paired_comparisons.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=comparisons[0].keys())
        writer.writeheader()
        writer.writerows(comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="20 iterations instead of 500")
    main(20 if parser.parse_args().quick else 500)

"""Generate the two fixed CVRP pilot splits. Run from the repository root."""

import argparse

from pathlib import Path

import torch

from rl4co.data.utils import load_npz_to_tensordict, save_tensordict_to_npz

from routefinder.envs.mtvrp import MTVRPGenerator

ROOT = Path(__file__).resolve().parent
SPLITS = {"val": 124, "test": 125}


def add_data_args(parser):
    parser.add_argument("--customers", type=int, choices=(50, 100), default=50)
    parser.add_argument("--instances", type=int, default=100, help="Per saved split")
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "generated_datasets" / "output" / "dual"
    )


def split_path(args, split):
    return (
        args.data_dir
        / split
        / (
            f"cvrp_n{args.customers}_instances{args.instances}"
            f"_fleet{args.customers}_seed{SPLITS[split]}.npz"
        )
    )

# Mixed fleet correction

class MixedFleetGenerator(MTVRPGenerator):
    def _generate(self, batch_size):
        td = super()._generate(batch_size)

        scale = td["capacity_original"]
        demand = (td["demand_linehaul"] * scale).round().long().sum(1, keepdim=True)
        #Recover original integer demands and calculates their sum for each instance
        caps = td["vehicle_capacities"]
        speeds = td["vehicle_speeds"]
        #generated vehicle capacities and speeds for each instance, 
        #create an index for each vehicle in the pool
        slots = torch.arange(caps.size(1), device=caps.device)

        for attempt in range(1025):
            #recalculate the slack-zero budget after each reshuffle
            capacity = (caps * scale).round().long()
            lower = (capacity.cumsum(1) < demand).sum(1, keepdim=True) + 1

            mixed = ((slots < lower) & (caps != caps[:, :1])).any(1) #check which vehicles have different capacity from the first one
            if mixed.all():
                break
            if attempt == 1024:
                raise RuntimeError("Could not obtain a mixed fleet at slack 0.")

            # Only reorder invalid rows. Each vehicle keeps its own speed.
            order = torch.rand_like(caps[~mixed]).argsort(1)

            caps[~mixed] = caps[~mixed].gather(1, order)
            speeds[~mixed] = speeds[~mixed].gather(1, order)

        td["vehicle_capacity"] = caps[:, :1].clone()
        td["speed"] = speeds[:, :1].clone()

        return td


#

def make_generator(customers):
    return MixedFleetGenerator(
        num_loc=customers,
        variant_preset="cvrp",
        fleet_mode="two_type",
        fleet_size=customers,
        small_vehicle_capacity=20.0,
        large_vehicle_capacity=40.0,
        small_vehicle_speed=0.5,
        large_vehicle_speed=1.0,
    )


def generate(args):
    for split, seed in SPLITS.items():
        path = split_path(args, split)
        torch.manual_seed(seed)
        td = make_generator(args.customers)([args.instances])
        if path.exists() and not args.overwrite:
            existing = load_npz_to_tensordict(str(path))
            if set(existing.keys()) != set(td.keys()) or any(
                not torch.equal(existing[key], td[key]) for key in td.keys()
            ):
                raise FileExistsError(
                    f"Different data at {path}. Change --data-dir or use --overwrite."
                )
            print(f"Verified existing {split} split at {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        save_tensordict_to_npz(td, str(path))
        print(f"Saved {len(td)} {split} instances (seed {seed}) to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing pilot files"
    )
    generate(parser.parse_args())

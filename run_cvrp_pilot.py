"""CVRP pilot with ordered two-type fleets. Run generate_cvrp_pilot.py first."""

import argparse
import csv
import json
import math
import time

from pathlib import Path

import torch

from rl4co.data.utils import load_npz_to_tensordict
from rl4co.utils.ops import unbatchify

from generate_cvrp_pilot import ROOT, SPLITS, add_data_args, make_generator, split_path
from routefinder.envs.mtvrp import MTVRPEnv
from routefinder.models.env_embeddings.mtvrp.context import CVRPFleetContext
from routefinder.models.finetuning.eal import efficient_adapter_layers
from routefinder.models.model import RouteFinderBase
from run_eal_heterogeneous import load_from_checkpoint_no_setup
from run_fleet_size_only import calculate_fleet_budget, test as decode

MODES = ("masking_only", "original", "eal_full", "eal_frozen")
SLACKS = (0, 1, 2)


def load_split(args, split):
    path = split_path(args, split)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}")
    td = load_npz_to_tensordict(str(path))
    n = args.customers
    if len(td) != args.instances or td["locs"].shape[1:] != (n + 1, 2):
        raise ValueError(f"Unexpected split size or customer count in {path}")

    speeds = td["vehicle_speeds"]
    capacities = td["vehicle_capacities"] * td["capacity_original"]
    demands = td["demand_linehaul"] * td["capacity_original"]
    if not torch.allclose(demands, demands.round()) or not (demands > 0).all():
        raise ValueError(f"Expected positive, integer raw demands in {path}")
    small = (speeds == 1) & (capacities == 20)
    large = (speeds == 2) & (capacities == 40)
    if (
        speeds.shape != (len(td), n)
        or not (small | large).all()
        or not (small.any(-1) & large.any(-1)).all()
    ):
        raise ValueError(f"Expected a two-type vehicle pool in {path}")
    return td[:4] if args.smoke else td


def set_budget(td, slack=None):
    #how many vehicles per instance, based on demand and slack
    """Use exact integer CVRP units for prefix comparisons, normalized inputs for RF."""
    # Summing normalized float32 demands as doubles can add a vehicle at exact fits.
    units = {
        key: (td[key] * td["capacity_original"]).round().long()
        for key in ("demand_linehaul", "demand_backhaul", "vehicle_capacities")
    }
    units["num_vehicles"] = td["num_vehicles"]
    lower = calculate_fleet_budget(units, mode="lower_bound", slack=0) #this step only calculates the bound
    if slack is None:
        slack = torch.randint_like(lower, low=0, high=len(SLACKS))
    budget = lower + slack
    max_budget = int(budget.max())
    #verify that the generated vehicle pool 
    #contains enough vehicles to satisfy every requested budge
    if max_budget > td["vehicle_capacities"].size(-1):
        raise ValueError("The stored fleet is too small for this budget.")
    td["num_vehicles"] = budget #asign fleet budget
    # Slots beyond every row's budget cannot contribute to attention.
    for key in ("vehicle_speeds", "vehicle_capacities"):
        td[key] = td[key][:, :max_budget] #limit how many vehicles to process
    return budget - lower #returns slack but td also gets updated in td["num_vehicles"]


def training_batch(generator, instance_num, rng):
    with torch.random.fork_rng(devices=[]): #to keep random numbers of instance gen indepedent from random nums of model execution
        torch.set_rng_state(rng.get_state()) #get state from the seed for the rng
        batch = generator([instance_num])
        slacks = set_budget(batch) #assigns a slack
        rng.set_state(torch.get_rng_state()) #save the updated state so next batch is not the same
    return batch, slacks


def create_policy(args, mode):
    # Each mode starts at the same
    #  RF-TE checkpoint.
    model = load_from_checkpoint_no_setup(RouteFinderBase, str(args.checkpoint))
    #Install the frozen-column gradient hook
    original = model.policy.to(args.device).eval() #retrieve original policy
    if mode in ("masking_only", "original"): #masking_only results in reguires_grad_(False) but original reguires_grad_(True)
        return original.requires_grad_(mode == "original"), None #return RF with masking, or fine-tuned without new features
    torch.manual_seed(args.seed)
    context = original.decoder.context_embedding
    if context.project_context.in_features != context.embed_dim + 3:
        raise ValueError("Expected original RouteFinder decoder with three state inputs.")
    frozen = mode == "eal_frozen"  #boolean, if eal_frozen then eal and vehicle encoder are trainable, if eal_full then nothing is frozen
    model = efficient_adapter_layers(
        model,
        init_embedding_cls=None,
        init_embedding_num_new_feats=0,
        context_embedding_cls=CVRPFleetContext,
        context_embedding_num_new_feats=context.embed_dim + 3,
        context_embedding_kwargs={"default_remain_dist": context.default_remain_dist},
        new_features_only=frozen,
        train_fleet_encoder=frozen,
    )
    if not frozen:
        model.policy.requires_grad_(True) #
    return model.policy, original


def check_pretrained_weights(policy, original, check_zero=False):
    """Check all pretrained tensors, including the original projection columns."""
    #check that pretrained parameters have been kept unchanged
    current = policy.state_dict()
    for name, old in original.state_dict().items():
        new = current[name]
        if name == "decoder.context_embedding.project_context.weight":
            if check_zero and new[:, old.size(1) :].count_nonzero():
                raise RuntimeError("The new EAL columns must start at zero.")
            new = new[:, : old.size(1)] #compare only the original 131 columns
        if not torch.equal(new, old):
            raise RuntimeError(f"Unexpected change in pretrained tensor {name}")


@torch.inference_mode() #disable gradient tracking for the next function
def check_initial_actions(policy, original, env, validation, args):
    # confirms that as long as the new weights are zero, the model has to give the exactly same solutions as the original one
    check_pretrained_weights(policy, original, check_zero=True)
    policy.eval()
    for slack in SLACKS:
        probe = validation[:2].clone() #just 2 validation instances, clone because set_budget modiies the td
        set_budget(probe, slack)
        state = env.reset(probe).to(args.device) #init environment
        def actions(routing_policy):
            return routing_policy(
                state.clone(),
                env,
                phase="test",
                decode_type="multistart_greedy",
                num_starts=min(args.eval_starts, 8),
                select_best=False,
                return_actions=True, #return all trajectories for comparison
            )["actions"] #parameter can be either original or policy (EAL modified)
        #actions: node selections
        if not torch.equal(actions(original), actions(policy)):
            raise RuntimeError(f"zero-init EAL changed initial actions")
    print("Verified original weights, zero EAL columns and identical probe actions at all slacks.")


def train_epoch(policy, env, optimizer, rng, args, epoch):
    # Keep the frozen backbone normalization and dropout in eval mode
    if args.mode == "eal_frozen":
        policy.eval()
        policy.decoder.context_embedding.train()
        #
    else:
        policy.train() #full fine tuning
        #used for original and eal_full
    #TRAINING STATS
    total_loss, penalty, unserved, completed = 0.0, 0.0, 0.0, 0.0
    slack_counts = torch.zeros(len(SLACKS), dtype=torch.long) #how many instances are gen at each slack
    total = args.instances_per_epoch
    #iterate per batches, first iter covers instances 0 through ...batch_size
    for start in range(0, total, args.batch_size):
        size = min(args.batch_size, total - start)
        batch, slacks = training_batch(env.generator, size, rng)
        slack_counts += torch.bincount(slacks.flatten(), minlength=len(SLACKS))
        optimizer.zero_grad(set_to_none=True)
        #we reduce the amount of simultanous instances running, by dividing the batch in mini batches, 
        #but the parameters only gets updated by the end of the batch, making it escentially the same
        for offset in range(0, size, args.micro_batch_size):
            part = batch[offset : offset + args.micro_batch_size]
            state = env.reset(part.clone()).to(args.device)
            out = policy(
                state,
                env,
                phase="train",
                decode_type="multistart_sampling",
                num_starts=args.train_starts,
                select_best=False,
                return_actions=False,
            )
            details = env.evaluation_result
            reward = unbatchify(
                env.get_training_reward(args.penalty_scale), args.train_starts
            )
            logp = unbatchify(out["log_likelihood"], args.train_starts)
            advantage = (reward - reward.mean(-1, keepdim=True)).detach()
            loss = -(advantage * logp).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss at epoch {epoch}, offset {start + offset}"
                )
            # Combine micro-batches into one mean gradient, even on a short final batch.
            (loss * (len(part) / size)).backward()
            total_loss += loss.item() * len(part)
            penalty += args.penalty_scale * details["round_trip_penalty"].sum().item()
            unserved += details["unserved_customers"].sum().item()
            completed += (~details["failed"]).sum().item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if (
            start == 0
            or (start // args.batch_size + 1) % 10 == 0
            or start + size == total
        ):
            print(f"{args.mode} epoch {epoch} | {start + size}/{total} | " f"mean loss {total_loss / (start + size):.4f}", flush=True,)

    rollouts = total * args.train_starts
    return dict(
        epoch=epoch,
        instances=total,
        loss=total_loss / total,
        sampled_completion_rate=completed / rollouts,
        mean_unserved=unserved / rollouts,
        mean_penalty=penalty / rollouts,
        **{f"slack_{s}": int(slack_counts[s]) for s in SLACKS},
    )


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_key(rows):
    #compare the validation results to select the best checkpoint
    costs = [row["duration"] for row in rows if row["completed"]] #duration of completed instances
    return len(costs), -sum(costs) / len(costs) if costs else -math.inf


@torch.inference_mode()
def evaluate(policy, env, data, args, split, epoch):
    """Reuse the sweep decoder. A failed candidate never contributes a duration."""
    #measure the performance of a policy 
    # on a fixed dataset under different fleet-size budget
    policy.eval()
    rows, summaries = [], [] #rows has instances and summaries the results per slack
    for slack in SLACKS:
        fixed = data.clone()
        set_budget(fixed, slack)
        group = []  #results exclusively to the current slack
        for start in range(0, len(fixed), args.eval_batch_size):
            batch = fixed[start : start + args.eval_batch_size]
            initial = env.reset(batch.clone()).to(args.device)
            #from run_fleet_size_only, test function is decode
            out = decode(
                policy,
                initial.clone(),
                env,
                num_augment=args.augmentations,
                num_starts=args.eval_starts,
                device=args.device,     ) #solution construction
            solved = out["has_solution"]
            if solved.any():
                env.check_solution_validity(
                    initial[solved], out["best_aug_actions"][solved]
                )
            # If every candidate failed, report the smallest unserved count.
            counts = unbatchify(
                env.evaluation_result["unserved_customers"],  (args.augmentations, args.eval_starts),  )
            missing = counts.amin(dim=(1, 2)) #track the one that left less missing
            #we evaluate the best available candidate solution, 
            #so we measure how many remain unserved in the best attempt
            durations = -out["max_aug_reward"]
            #iterates through the evaluation results 
            #of each individual instance in the current batch
            for index, (budget, u, duration) in enumerate(
                zip(
                    batch["num_vehicles"].flatten().tolist(),
                    missing.tolist(),
                    durations.tolist(),
                )
            ):
                group.append(
                    dict(
                        mode=args.mode,
                        split=split,
                        epoch=epoch,
                        slack=slack,
                        instance=start + index,
                        budget=budget,
                        completed=(u == 0),
                        unserved=u,
                        duration=duration if u == 0 else None,     )   )
        count, neg_cost = validation_key(group) #pnce all instances have been evaluated for a specific slack
        #unsuccessful instances should contribute to the completion and unserved customer metrics
        #but their partial travel duration should be excluded from the reported solution cost
        summaries.append(
            dict(
                mode=args.mode,
                split=split,
                epoch=epoch,
                slack=slack,
                instances=len(group),
                completed=count,
                completion_rate=count / len(group),
                mean_unserved=sum(r["unserved"] for r in group) / len(group),
                mean_duration=-neg_cost if count else None,
                budget_min=int(fixed["num_vehicles"].min()),
                budget_max=int(fixed["num_vehicles"].max()),
            )
        )
        rows.extend(group)
        duration = f"{-neg_cost:.4f}" if count else "n/a"
        print(
            f"{args.mode} {split} epoch {epoch} | slack {slack} | completed {count}/{len(group)} "
            f"| duration {duration} | mean unserved {summaries[-1]['mean_unserved']:.2f}",
            flush=True,
        )
    return rows, summaries


def paired_comparisons(by_mode):
    #Compare the performance of different configurations 
    #on commonly completed instances
    comparisons = []
    for a, b in (
        ("masking_only", "original"), #eval contribution of fine tuning
        ("masking_only", "eal_full"), #eval contribution of adaptation 
        ("original", "eal_full"),   #eval the effect of adding fleet info
        ("eal_full", "eal_frozen"), #eval the effect of fine tuning the pretrained backbone
    ):
        if a not in by_mode or b not in by_mode:
            continue
        for slack in SLACKS:
            left = {
                r["instance"]: r["duration"]
                for r in by_mode[a]
                if r["slack"] == slack and r["completed"]
            }
            right = {
                r["instance"]: r["duration"]
                for r in by_mode[b]
                if r["slack"] == slack and r["completed"]
            }
            common = left.keys() & right.keys()
            n = len(common)
            cost_a = sum(left[i] for i in common) / n if n else None
            cost_b = sum(right[i] for i in common) / n if n else None
            comparisons.append(
                dict(
                    split=by_mode[a][0]["split"],
                    slack=slack,
                    model_a=a,
                    model_b=b,
                    completed_a=len(left),
                    completed_b=len(right),
                    paired_n=n,
                    duration_a=cost_a,
                    duration_b=cost_b,
                    change_pct=100 * (cost_b / cost_a - 1) if cost_a else None,
                )
            )
    return comparisons


def run_mode(args, folder, validation):
    folder.mkdir()
    generator = make_generator(args.customers)
    env = MTVRPEnv(
        generator=generator,
        enforce_fleet_limit=True,
        integer_cvrp_loads=True,
        handle_dead_ends=True,
        check_solution=False,
    )
    policy, original = create_policy(args, args.mode)
    if policy.test_decode_type != "multistart_greedy":
        raise ValueError(
            "This pilot requires a RouteFinder multistart_greedy checkpoint."
        )
    if original is not None:
        check_initial_actions(policy, original, env, validation, args)
    if args.mode != "eal_frozen":
        del original
    config = {
        **vars(args),
        "torch_version": str(torch.__version__),
        "fleet_mode": "two_type",
        "data_seeds": SPLITS,
        "slacks": SLACKS,
        "training_slack": "uniform_per_instance",
        "integer_cvrp_loads": True,
        "budget": "ordered_capacity_lower_bound_plus_slack",
        "training_penalty": "sum_depot_round_trips_at_slowest_permitted_speed",
        "validation_selection": "max total completions across slacks, then min mean solved duration",
        "context_inputs": policy.decoder.context_embedding.project_context.in_features,
        "trainable_parameters": [
            n for n, p in policy.named_parameters() if p.requires_grad
        ],
        "pretrained_projection_columns_frozen": args.mode
        in ("masking_only", "eal_frozen"),
        "evaluation_decode": policy.test_decode_type,
    }
    (folder / "config.json").write_text(
        json.dumps(config, default=str, indent=2), encoding="utf-8"
    )

    history, training = [], []
    best_epoch = 0
    if args.mode == "masking_only":
        rows, history = evaluate(policy, env, validation, args, "val", 0)
        write_rows(folder / "validation.csv", history)
        write_rows(folder / "validation_instances.csv", rows)
    else:
        rng = torch.Generator().manual_seed(args.seed)
        torch.manual_seed(args.seed)
        optimizer = torch.optim.Adam(
            [p for p in policy.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.0,
        )
        best = None
        for epoch in range(1, args.epochs + 1):
            started = time.perf_counter()
            metrics = train_epoch(policy, env, optimizer, rng, args, epoch)
            metrics["training_seconds"] = round(time.perf_counter() - started, 3)
            training.append(metrics)
            write_rows(folder / "training.csv", training)
            if args.mode == "eal_frozen":
                check_pretrained_weights(policy, original)
            rows, summary = evaluate(policy, env, validation, args, "val", epoch)
            history.extend(summary)
            write_rows(folder / "validation.csv", history)
            score = validation_key(rows)
            if best is None or score > best:
                best = score
                tmp = folder / "best.tmp"
                torch.save(
                    {
                        "mode": args.mode,
                        "epoch": epoch,
                        "policy": policy.state_dict(),
                        "customers": args.customers,
                        "seed": args.seed,
                    },
                    tmp,
                )
                tmp.replace(folder / "best.pt")
                write_rows(folder / "validation_instances.csv", rows)
                print(f"Selected {args.mode} epoch {epoch}", flush=True)

        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        policy.load_state_dict(saved["policy"], strict=True)
        best_epoch = saved["epoch"]
        print(f"Reloaded {args.mode} epoch {best_epoch}", flush=True)

    # Smoke checks deliberately leave the held-out test data unopened.
    if args.smoke:
        if args.mode != "masking_only":
            rows, _ = evaluate(policy, env, validation, args, "val", best_epoch)
            if validation_key(rows) != best:
                raise RuntimeError(
                    "Reloaded checkpoint does not reproduce validation results."
                )
        return rows
    test_data = load_split(args, "test")
    if torch.equal(test_data["locs"], validation["locs"]):
        raise ValueError("Test and validation contain the same locations.")
    rows, summary = evaluate(policy, env, test_data, args, "test", best_epoch)
    write_rows(folder / "test_instances.csv", rows)
    write_rows(folder / "test.csv", summary)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    add_data_args(parser)
    parser.add_argument(
        "--mode",
        choices=("all", *MODES),
        default="all",
        help="Run the baseline, a single training mode, or all four independently",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Trusted RF-TE checkpoint (default matches --customers)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results_hypothesis" / "cvrp_pilot"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--seed", type=int, default=123, help="Training seed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--instances-per-epoch", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Instances per optimizer update"
    )
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=16,
        help="Instances per forward/backward pass",
    )
    parser.add_argument("--train-starts", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument(
        "--eval-starts", type=int, help="Default is one start per customer"
    )
    parser.add_argument("--augmentations", type=int, choices=(1, 8), default=8)
    parser.add_argument(
        "--penalty-scale",
        type=float,
        default=1.0,
        help="Multiplier on the round-trip sum",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two tiny updates per training mode, validation only",
    )
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = (
            ROOT / "checkpoints" / str(args.customers) / "rf-transformer.ckpt"
        )
    if args.eval_starts is None:
        args.eval_starts = args.customers
    if args.smoke:
        args.epochs, args.instances_per_epoch, args.batch_size = 2, 4, 4
        args.micro_batch_size = 2
        args.train_starts, args.eval_starts, args.augmentations = 2, 2, 1
    if (
        min(
            args.instances,
            args.epochs,
            args.instances_per_epoch,
            args.batch_size,
            args.micro_batch_size,
            args.eval_batch_size,
        )
        < 1
    ):
        parser.error("All counts and batch sizes must be positive.")
    if not (
        2 <= args.train_starts <= args.customers
        and 1 <= args.eval_starts <= args.customers
    ):
        parser.error("Use 2..N training starts and 1..N evaluation starts.")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.penalty_scale)):
        parser.error("--lr and --penalty-scale must be finite and positive.")
    if args.seed in SPLITS.values():
        parser.error("Use a training seed distinct from the evaluation split seeds.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA runtime.")
    if not args.checkpoint.is_file():
        parser.error(
            f"Missing {args.checkpoint}. Supply --checkpoint or run python scripts/download_hf.py --no-data"
        )
    return args


def main():
    args = parse_args()
    validation = load_split(args, "val")
    if not args.smoke and not split_path(args, "test").is_file():
        raise FileNotFoundError(
            f"Missing {split_path(args, 'test')}. Run generate_cvrp_pilot.py first."
        )
    label = "smoke" if args.smoke else "run"
    folder = (
        args.output_dir
        / f"n{args.customers}_seed{args.seed}"
        / f"{label}_{time.time_ns()}"
    )
    folder.mkdir(parents=True)
    print(f"Saving to {folder}", flush=True)
    by_mode = {}
    for mode in MODES if args.mode == "all" else (args.mode,):
        settings = argparse.Namespace(**vars(args))
        settings.mode = mode
        by_mode[mode] = run_mode(settings, folder / mode, validation)
    comparisons = paired_comparisons(by_mode)
    if comparisons:
        write_rows(folder / "paired_comparisons.csv", comparisons)
    print(f"Finished. Results in {folder}")


if __name__ == "__main__":
    main()

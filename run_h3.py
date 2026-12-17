import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", "--datasets", required=True, type=Path, help="An NPZ")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/100/rf-transformer.ckpt"))
    parser.add_argument("--instance-index", type=int, default=0,  help="index of the instance to trace")
    parser.add_argument("--fleet-size", type=int, default=None, help="Optional fixed fleet budget")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def print_step(step, current_node, current_vehicle, fleet_budget, logits, mask, action):
    scores, feasible, selected = logits[0].detach().cpu().tolist(), mask[0].detach().cpu().tolist(), int(action.item())

    lines = [
        f"\nStep {step:03d} | current node {current_node} | "
        f"vehicle {current_vehicle + 1}/{fleet_budget} | selected node {selected}",
        f"{'Node':>6} {'Raw logit':>16} {'Feasible':>10} {'Selected':>10}",
    ]
    for node, (score, allowed) in enumerate(zip(scores, feasible)):
        lines.append(
            f"{node:6d} {score:16.9g} {str(bool(allowed)):>10} "
            f"{'<--' if node == selected else '':>10}"
        )
    print("\n".join(lines), flush=True)



def trace_instance(policy, env, td):
    """Explicit decoding loop, with an insertion point for a future adaptation."""
    import torch
    from rl4co.utils.decoding import get_decoding_strategy
    #provides RouteFinder’s standard procedure for converting logits into an action

    # reset() can flag an immediate dead end before TorchRL adds its done
    # field. Stop here rather than treating the padding depot as a decision.
    if "evaluation_failed" in td and td["evaluation_failed"].all().item():
        td.set("done", torch.ones_like(td["done"], dtype=torch.bool))

    # Encode the nodes once; keep these embeddings available for future adapters.
    node_embeddings, _ = policy.encoder(td)
    strategy = get_decoding_strategy(
        "greedy",
        num_starts=0,
        temperature=getattr(policy, "temperature", 1.0),
        tanh_clipping=getattr(policy, "tanh_clipping", 0),
        mask_logits=True,
    )
    td, env, num_starts = strategy.pre_decoder_hook(td, env) #init decoding
    td, env, cached = policy.decoder.pre_decoder_hook(
        td, env, node_embeddings, num_starts
    )   #prepare units that come from the embedings

    num_customers = td["locs"].shape[-2] - 1
    max_steps = 2 * num_customers + 1
    step = 0
    while not td["done"].all().item():
        if step >= max_steps:
            raise RuntimeError(f"Decoding did not terminate within {max_steps} steps.")

        current_node = int(td["current_node"].item())
        current_vehicle = int(td["current_vehicle"].item())
        fleet_budget = int(td["num_vehicles"].item())

        raw_logits, mask = policy.decoder(td, cached, num_starts)
        if raw_logits.shape != mask.shape or raw_logits.shape != (1, num_customers + 1):
            raise RuntimeError(f"Expected one logit and mask per node; got {raw_logits.shape}, {mask.shape}.")
        if not mask.any().item():
            raise RuntimeError("No feasible node; the environment should mark this as a dead end.")

        # ---------------------------------------------------------------
        # FUTURE ADAPTATION POINT
        # Replace this clone with your fleet-conditioned logit correction.
        # node_embeddings, the original raw_logits and the current td are
        # available here. Keep the environment's feasibility mask intact.
        # ---------------------------------------------------------------
        logits = raw_logits.clone()

        # The standard RL4CO strategy applies clipping, the hard mask and
        # log-softmax, then selects the next node. It can modify its input,
        # so the clone above preserves the raw logits printed below.
        td = strategy.step(logits, mask, td)
        step += 1
        print_step(step, current_node, current_vehicle, fleet_budget,
                   raw_logits, mask, td["action"])
        td = env.step(td)["next"]

    if step:
        logprobs, actions, td, env = strategy.post_decoder_hook(td, env)
    else:
        # An instance can already be infeasible immediately after reset.
        actions = torch.empty((1, 0), dtype=torch.long, device=td.device)
        logprobs = torch.empty((1, 0), device=td.device)

    reward = env.get_reward(td, actions)
    return {"state": td, "actions": actions, "logprobs": logprobs, "reward": reward}

def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent
    dataset_path = args.dataset if args.dataset.is_absolute() else repo_root / args.dataset
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else repo_root / args.checkpoint
    for path in (dataset_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    import torch
    # Reuse the current branch's TorchRL compatibility aliases and trusted
    # checkpoint loader (weights_only=False, load_baseline=False).
    from run_eal_heterogeneous import load_from_checkpoint_no_setup
    from rl4co.data.utils import load_npz_to_tensordict
    from routefinder.envs.mtvrp import MTVRPEnv, MTVRPGenerator
    from routefinder.models.model import RouteFinderBase

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device)
    dataset = load_npz_to_tensordict(str(dataset_path))

    instance = dataset[args.instance_index:args.instance_index + 1].clone()
    required = {"locs", "vehicle_capacities", "vehicle_speeds", "num_vehicles"}
    num_customers = instance["locs"].shape[-2] - 1
    pool_size = instance["vehicle_capacities"].shape[-1]
    budget = int(instance["num_vehicles"].item()) if args.fleet_size is None else args.fleet_size
    instance["num_vehicles"] = torch.full_like(instance["num_vehicles"], budget, dtype=torch.long)

    # Reset from the saved instance: this generator is used for environment
    # configuration, not to regenerate or renormalize the loaded data.
    generator = MTVRPGenerator(num_loc=num_customers, fleet_size=pool_size)
    env = MTVRPEnv(generator=generator, check_solution=False,
                   enforce_fleet_limit=True, handle_dead_ends=True)
    model = load_from_checkpoint_no_setup(RouteFinderBase, str(checkpoint_path))
    policy = model.policy.to(device).eval()
    td = env.reset(instance).to(device)

    print(f"Dataset: {dataset_path}\nInstance index: {args.instance_index}", flush=True)
    print(f"Customers: {num_customers} | fleet budget: {budget} | device: {device}")
    print("Single greedy trajectory; node 0 is the depot; vehicle numbers start at 1.")
    with torch.inference_mode():
        result = trace_instance(policy, env, td)

    final = result["state"]
    unserved = int((~final["visited"][..., 1:]).sum().item())
    failed = bool(final["evaluation_failed"].item())
    print(f"\nSelected actions (0 = depot): {result['actions'][0].tolist()}")
    print(f"Completed: {unserved == 0 and not failed} | unserved customers: {unserved}")
    if not failed and unserved == 0:
        print(f"Travel duration: {-result['reward'].item():.6f}")
    else:
        print(f"Failure reason code: {int(final['evaluation_failure_reason'].item())}")
        print("The partial trajectory is not reported as a completed solution cost.")


if __name__ == "__main__":
    main()

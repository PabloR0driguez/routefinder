"""Small CPU regression tests. No checkpoint or dataset download required."""

from types import SimpleNamespace

import pytest
#identifies functions that begin with test_, 
#executes and reports whether they pass or fail
import torch

import run_cvrp_pilot as pilot

from generate_cvrp_pilot import generate, make_generator
from routefinder.envs.mtvrp import MTVRPEnv
from routefinder.models import RouteFinderPolicy

#init an environment for testing
def make_env():
    return MTVRPEnv(
        generator=make_generator(50),
        handle_dead_ends=True,
        integer_cvrp_loads=True,
        enforce_fleet_limit=True,
    )

#verify new penalty calc
def test_reward_counts_each_unserved_round_trip_once():
    env = make_env()
    td = env.reset(env.generator([3])) #3 instances with predetermined attributes
    td["locs"][:, :3] = torch.tensor([[0.0, 0.0], [0.4, 0.0], [0.0, 0.6]])
    td["visited"][:, 1:] = True
    td["visited"][:2, 1:3] = False
    td["total_duration"].fill_(12)
    td["vehicle_speeds"][:, :3] = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 2.0, 1.0], [1.0, 2.0, 1.0]]
    )
    td["num_vehicles"].fill_(2)
    td["current_vehicle"].fill_(1)
    #establish a fleet budget of two vehicles 
    #and indicate that the second vehicle is currently active
    #For instance 1 the slowest permitted vehicle has already been utilized
    #its speed must still be considered.
    #For instance 2 the slowest generated vehicle is outside the permitted budget
    #its speed must be excluded.
    #Update the active vehicle speed to that of the second vehicle
    td["speed"] = td["vehicle_speeds"][:, 1:2].clone()
    # First row uses a slow vehicle already consumed, second excludes it from the budget.
    evaluated = env.get_reward(td, torch.zeros((3, 1), dtype=torch.long)) #reward calc
    result = env.evaluation_result
    assert result["unserved_customers"].tolist() == [2, 2, 0]
    torch.testing.assert_close(
        result["round_trip_penalty"], torch.tensor([2.0, 1.0, 0.0]))
    torch.testing.assert_close(
        env.get_training_reward(), torch.tensor([-14.0, -13.0, -12.0]))
    torch.testing.assert_close(
        env.get_training_reward(2), torch.tensor([-16.0, -14.0, -12.0]))
    assert evaluated.tolist() == [-torch.inf, -torch.inf, -12.0]
    assert result["route_cost"].tolist() == [12.0, 12.0, 12.0]
    with pytest.raises(ValueError):
        env.get_training_reward(-1)

#verify the fleet-budget calc
def test_exact_prefix_and_fixed_slack():
    original = make_generator(50)([2])
    original["demand_linehaul"].fill_(4 / 40)  # 200 units, normalized sum 5
    original["vehicle_capacities"][0].fill_(20 / 40)
    original["vehicle_capacities"][1].fill_(40 / 40)
    for s in pilot.SLACKS:
        td = original.clone()
        pilot.set_budget(td, s)
        assert td["num_vehicles"].flatten().tolist() == [10 + s, 5 + s]
        assert torch.equal(td["vehicle_speeds"], original["vehicle_speeds"][:, : 10 + s])
    assert (original["num_vehicles"] == 50).all()

#verify capacity feasibility comparisons
def test_mask_accepts_exact_fit_and_rejects_overload():
    env = make_env()
    batch = env.generator([1])
    batch["vehicle_capacities"][0, 0] = 0.5
    batch["demand_linehaul"][0, :7] = torch.tensor([2, 4, 8, 2, 2, 2, 3]) / 40
    td = env.reset(batch)
    for customer in range(1, 6):
        td["action"] = torch.tensor([customer])
        td = env.step(td)["next"]
    assert td["action_mask"][0, 6]  # 18 + 2 = 20
    assert not td["action_mask"][0, 7]  # 18 + 3 = 21

#verify dataset generation and reproducibility
def test_generate_reproducible_separate_splits(tmp_path):
    args = SimpleNamespace(
        customers=50, instances=6, data_dir=tmp_path, overwrite=False, smoke=False
    )
    generate(args)
    val = pilot.load_split(args, "val")
    test = pilot.load_split(args, "test")
    assert len(val) == len(test) == 6
    assert not torch.equal(val["locs"], test["locs"])
    generate(args)  # verifies identical content in existing files
    assert len(list(tmp_path.rglob("*.npz"))) == 2

#verify training instance reproducibility and slack assignment
def test_data_stream_independent_of_policy_and_per_instance_slack():
    generator = make_generator(50)
    rng = torch.Generator().manual_seed(123)
    first, slacks = pilot.training_batch(generator, 32, rng)
    second, _ = pilot.training_batch(generator, 32, rng)
    torch.rand(1000)
    replay, replay_slacks = pilot.training_batch(
        generator, 32, torch.Generator().manual_seed(123)
    )
    assert set(slacks.flatten().tolist()) == set(pilot.SLACKS)
    assert torch.equal(slacks, replay_slacks)
    assert all(torch.equal(first[k], replay[k]) for k in first.keys())
    assert not torch.equal(first["locs"], second["locs"])

#verify the new decoder context attributes
def test_cvrp_context_excludes_spent_and_unavailable_vehicles():
    env = make_env()
    td = env.reset(env.generator([1]))
    td["current_vehicle"].fill_(1)
    td["num_vehicles"].fill_(3)
    td["vehicle_capacities"][0, :4] = torch.tensor([0.5, 1.0, 0.5, 1.0])
    td["vehicle_capacity"] = td["vehicle_capacities"][:, 1:2].clone()
    td["used_capacity_linehaul"].fill_(0.25)
    td["demand_linehaul"][:, 1:] = 1 / 40
    td["visited"][:, 1:11] = True
    context = pilot.CVRPFleetContext()
    features = context._state_embedding(torch.rand(1, 51, 128), td)
    # Two remaining vehicles, 1.25 available capacity, 1.0 outstanding of 1.25.
    torch.testing.assert_close(features[0, -3:], torch.tensor([2 / 50, 1.0, 0.8]))

#verify EAL init and weight freezing
@pytest.mark.parametrize("mode", ["original", "eal_full", "eal_frozen"])
def test_trainable_weights_and_eal_initialization(mode, monkeypatch):
    def loader(*_):
        return SimpleNamespace(policy=RouteFinderPolicy(num_encoder_layers=1))

    monkeypatch.setattr(pilot, "load_from_checkpoint_no_setup", loader)
    args = SimpleNamespace(checkpoint="unused", device="cpu", seed=123)
    policy, original = pilot.create_policy(args, mode)
    if mode == "original":
        assert original is None
        assert all(p.requires_grad for p in policy.parameters())
        assert policy.decoder.context_embedding.project_context.in_features == 131
        return
    context = policy.decoder.context_embedding
    pilot.check_pretrained_weights(policy, original, check_zero=True)
    env = make_env()
    td = env.reset(env.generator([2]))
    embeddings = torch.rand(2, 51, 128)
    torch.testing.assert_close(
        context(embeddings, td), original.decoder.context_embedding(embeddings, td)
    )
    optimizer = torch.optim.Adam(
        [p for p in policy.parameters() if p.requires_grad], lr=3e-4
    )
    previous = context.fleet_encoder.veh_encoder_mlp[0].weight.detach().clone()
    for _ in range(2):
        optimizer.zero_grad()
        context(embeddings, td).square().mean().backward()
        optimizer.step()
    assert context.project_context.weight[:, 131:].count_nonzero() > 0
    assert not torch.equal(context.fleet_encoder.veh_encoder_mlp[0].weight, previous)
    if mode == "eal_frozen":
        assert not any(p.requires_grad for p in policy.encoder.parameters())
        pilot.check_pretrained_weights(policy, original)
    else:
        assert all(p.requires_grad for p in policy.parameters())
        assert not torch.equal(
            context.project_context.weight[:, :131],
            original.decoder.context_embedding.project_context.weight,
        )

#verify checkpoint selection and paired comparisons
def test_checkpoint_order_and_paired_durations():
    def row(i, cost):
        return dict(
            instance=i, split="test", slack=0, completed=cost is not None, duration=cost
        )

    a = [row(0, None), row(1, 10), row(2, 12)]
    b = [row(0, 2), row(1, None), row(2, 9)]
    assert pilot.validation_key(b) > pilot.validation_key(a)
    assert pilot.validation_key(a) > pilot.validation_key([row(0, 1)])
    assert pilot.validation_key([row(0, None)])[0] == 0
    pairs = pilot.paired_comparisons({"original": a, "eal_full": b})
    assert pairs[0]["paired_n"] == 1 and pairs[0]["change_pct"] == -25
    assert pairs[1]["paired_n"] == 0 and pairs[1]["change_pct"] is None

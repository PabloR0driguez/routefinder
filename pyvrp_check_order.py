from pyvrp import Model
from pyvrp.stop import MaxIterations

model = Model()

depot = model.add_depot(x=0, y=0)
customer = model.add_client(x=1, y=0, delivery=30)

model.add_edge(depot, customer, distance=1)
model.add_edge(customer, depot, distance=1)

model.add_vehicle_type(num_available=1, capacity=20)
model.add_vehicle_type(num_available=1, capacity=40)

result = model.solve(
    stop=MaxIterations(20), seed=123, display=False
)

assert result.is_feasible()

used = [route.vehicle_type() for route in result.best.routes()]

print("Vehicle types used:", used)
assert used == [1]
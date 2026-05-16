"""Controllers used to model idling behavior"""

from simulation.controller import Controller
from simulation.environment import Environment
from simulation.core.vehicle import Vehicle
from simulation.core.action import Action, merge
from simulation.core.event import Event, PickupDropoff, VehicleArrival
from simulation.core.vehicle_state import VehicleState
from simulation.core.vehicle_plan import VehiclePlan, VehiclePlanEntry
from numpy.linalg import norm
from numpy.random import default_rng
import numpy as np

class RandomRebalanceController(Controller):
    def __init__(self, env: Environment):
        self._env = env
        self._vehicle_ids = list(env.get_vehicles_ids())
        self.geo = env.get_geography()

    
    def process_event(self, event: Event) -> Action:
        if isinstance(event, PickupDropoff):
            vehicle = self._env.get_vehicle(event.vehicle_id)
            if vehicle.state == VehicleState.IDLING and vehicle.assigned_passengers == 0:
                # get random location
                location_id = self.geo.get_random_location()
                vehicle_plan = VehiclePlan([VehiclePlanEntry(location_id, set())])
                return Action(vehicle_plans={vehicle.id: vehicle_plan},
                              vehicle_states={vehicle.id: VehicleState.DRIVING})
        elif isinstance(event, VehicleArrival):
            vehicle = self._env.get_vehicle(event.vehicle_id)
            if vehicle.state == VehicleState.IDLING and vehicle.assigned_passengers == 0:
                # get random location
                location_id = self.geo.get_random_location()
                vehicle_plan = VehiclePlan([VehiclePlanEntry(location_id, set())])
                return Action(vehicle_plans={vehicle.id: vehicle_plan},
                              vehicle_states={vehicle.id: VehicleState.DRIVING})
        else:
            return Action()
    
    def update_vehicle_plans(self, vehicle_plans):
        pass
    
class ClusteringRebalanceController(Controller):
    def __init__(self, env: Environment, num_regions_min: int = 5, num_hubs: int = 5, style:str = 'probability'):
        self._env = env
        self._vehicle_ids = list(env.get_vehicles_ids())
        self.geo = env.get_geography()
        self.rng = default_rng(seed=42)
        self.style = style
        self.region_div = self.geo.get_regions(k_min=num_regions_min) #TODO: make this a parameter and maybe also the clustering method
        self.hubs, self.probs = self._generate_hubs(num_hubs=num_hubs) #TODO: make this a parameter and maybe also the method of generating hubs

    
    def process_event(self, event: Event) -> Action:
        if isinstance(event, PickupDropoff):
            vehicle = self._env.get_vehicle(event.vehicle_id)
            if vehicle.state == VehicleState.IDLING and vehicle.assigned_passengers == 0:
                # get random location
                location_id = self._pick_closest_hub(vehicle, style=self.style)
                vehicle_plan = VehiclePlan([VehiclePlanEntry(location_id, set())])
                return Action(vehicle_plans={vehicle.id: vehicle_plan},
                              vehicle_states={vehicle.id: VehicleState.DRIVING})
        elif isinstance(event, VehicleArrival):
            vehicle = self._env.get_vehicle(event.vehicle_id)
            if vehicle.state == VehicleState.IDLING and vehicle.assigned_passengers == 0:
                # get random location
                location_id = self._pick_closest_hub(vehicle, style=self.style)
                vehicle_plan = VehiclePlan([VehiclePlanEntry(location_id, set())])
                return Action(vehicle_plans={vehicle.id: vehicle_plan},
                              vehicle_states={vehicle.id: VehicleState.DRIVING})
        else:
            return Action()
    
    def update_vehicle_plans(self, vehicle_plans):
        pass
        
    def _generate_hubs(self, num_hubs:int = 5):
        """Generate hubs for idling hubs based on demand
        Args:
            num_hubs (int, optional): Number of hubs to generate. Defaults to 5.
        Returns:
            List of location ids of center of regions to be used as hubs
        """ 
        region_demands = {}
        for region_id, region in self.region_div.regions.items():
            region_demands[region_id] = 0
        for passenger in self._env._passengers.items():
            pickup_id = passenger[1].location_pickup
            region_id = self.region_div.location_to_region[pickup_id]
            region_demands[region_id] += 1
        hub_regions = sorted(region_demands, key=region_demands.get, reverse=True)[:num_hubs]
        hubs = []
        probs = []
        for region_id in hub_regions:
            region_center = self.region_div.get_region_id_center(region_id)
            hubs.append(region_center)
            probs.append(region_demands[region_id])
        probs = probs / np.sum(probs)
        probs[-1] = 1.0 - probs[:-1].sum()
        return hubs,probs
    
    def _pick_closest_hub(self, vehicle:Vehicle,  style:str= "closest"):
        """Pick the closest hub to the vehicle
        Args:
            vehicle: Vehicle to pick hub for
        Returns:
            Hub location id
        """
        if style == "closest":
            closest_hub = None
            closest_distance = float('inf')
            for hub in self.hubs:
                distance = self.geo.get_distance(vehicle.get_next_location_in_traj(), hub)
                if distance < closest_distance:
                    closest_distance = distance
                    closest_hub = hub
            return closest_hub
        elif style == "probability":
            chosen_hub = self.rng.choice(self.hubs,p=self.probs)
            return chosen_hub
            
            
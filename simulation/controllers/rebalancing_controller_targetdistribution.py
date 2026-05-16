from typing import Any
import uuid
import numpy as np
import copy
import networkx as nx
import pickle
from datetime import datetime
import os

from simulation.controller import Controller
from simulation.environment import Environment
from simulation.metrics.rebalancing_metrics import RebalancingMetrics
from simulation.core.action import Action
from simulation.core.event import Event, ControllerTimingTick, RideRequest
from simulation.core.vehicle_state import VehicleState
from simulation.core.vehicle_plan import VehiclePlan, VehiclePlanEntry
from simulation.geo import RegionDivision
from simulation.utils.simtime import SimTime

from rebalancing.quantized_gossiping import RebalancingAlgorithm

from evaluation.utils import plot_region

class TargetDistribution:
    """target distribution for the rebalancing controller"""

    TIMESLICE_S = float(30*60)
    """Timeslice one target distribution is for"""

    def __init__(self,
                 env: Environment,
                 region_division: RegionDivision,
                 regionid_to_nodeindex: dict[uuid.UUID,int]):
        self._sim_duration = env.sim_duration_s
        self._num_slices = int(np.ceil(self._sim_duration / TargetDistribution.TIMESLICE_S) + 1)
        # amount of timeslices and an extra for everything outside
        self._num_regions = region_division.num_regions()
        distribution = np.zeros((self._num_regions,self._num_slices), dtype=np.float64)

        # go through all ride requests (NOTE: THIS IS VERY ILLEGAL)
        for event in env._event_queue._event_queue:
            if not isinstance(event.item, RideRequest):
                continue
            pickup_time = event.item.timepoint
            pickup_loc = event.item.location_pickup

            # get right time index
            slice_index = self._timepoint_to_targetslice(pickup_time)
            # get ride node
            region_id = region_division.location_to_region[pickup_loc]
            node_index = regionid_to_nodeindex[region_id]

            distribution[node_index,slice_index] += 1

        self._distribution: np.ndarray = distribution / np.sum(distribution, axis=0) #normalize each slice

    def _timepoint_to_targetslice(self, timepoint:SimTime) -> int:
        time = timepoint.time_s

        if time >= self._sim_duration:
            return self._num_slices-1

        return int(np.floor(time / TargetDistribution.TIMESLICE_S))  

    def get_target_dist(self,
                        time: SimTime,
                        sum_spots: None|int = None):
        """Get the target distribution for a timepoint, normalize if sum_spots is nto None"""
        idx_slice = self._timepoint_to_targetslice(time)

        dist = self._distribution[:,idx_slice].reshape(-1,)

        if sum_spots is None:
            return dist
        
        return dist * sum_spots
    

class RebalancingControllerTargetDist(Controller):
    """
    Rebalancing controller that rebalances to a target distibutions: just does rebalancing!

    Needs timing events with its ID.

    Do NOT instanciate on its own (unless for testing), use 
    a `CombinedController` to give any controller this rebalancing feature

    Attributes
    ----------
    _timing_event_identification: uuid.UUID
        (private) identification for the timing events
    _region_division: RegionDivision
        (private) how the regions are devided
    _env: Environment
        (private) Reference to the environment
    _T_trip: float
        (private) expected time it takes for a trip from one region to the other
    _vehicle_ids: list[uuid.UUID]
        (private) vehicle IDs
    _rng: 
        (private) random number generator
    _storage_timestamps
        (private) store the timestamps in s
    _storage_spots
        (private) store the amount of spots in each region (np.ndarray)
    _storage_empty_vehicles
        (private) store the amount of free vehicles in each reagion (np.ndarray)
    _storage_nodeid_to_regionid
        (private) mapping of the position in the array to the region id
    """

    DEBUG_PRINT = False

    DO_REBALANCING = True
    """Enable or disable rebalancing. Useful to record spead over regions without doing rebalancing."""

    REGION_PATH = None
    """set to a path to load the file OR None to generate"""
    
    PLOT_SAMPLE_TARGETDIST = False
    """plot a sample targetdistribution"""

    ACTIVATION_PERIOD_S = None
    """Activation period of the rebalancing algorithm in seconds. If set to None it uses the maximal travel time between region centroids."""

    def __init__(self,
                 env: Environment,
                 num_regions_min: int = 5):
        """
        Parameters
        ----------
        env: Environment
            reference to environment (to know about vehicles and to talk to geography)
        num_regions_min: int
            minimal amount of regions
        """
        self._env = env
        self._timing_event_identification = uuid.uuid4()

        # get partitions --> do partitions in geography!
        geo = env.get_geography()
        if RebalancingControllerTargetDist.REGION_PATH is None:
            self._region_division = geo.get_regions(k_min=num_regions_min)
        else:
            with open(RebalancingControllerTargetDist.REGION_PATH, "rb") as f:
                self._region_division: RegionDivision = pickle.load(f)

        # set up node id <-> region id map
        self._regionid_to_nodeindex = {
            data['region_uuid']: node
            for node,data in self._region_division.region_graph.nodes(data=True)
        } #Note: HAS TO CORRESPOND WITH THE INDEX OF THE NODES IN THE GRAPH
        self._nodeindex_to_regionid = {
            v:k for k,v in self._regionid_to_nodeindex.items()
        } #inverse map

        # set up timing itervals
        max_center_trip_time = self._region_division.get_max_center_trip_time()
        if RebalancingControllerTargetDist.ACTIVATION_PERIOD_S is None:
            self._T_trip = max_center_trip_time
        else:
            self._T_trip = float(self.ACTIVATION_PERIOD_S)
        print(f"Set the activation period of the rebalancing controller to target distribution to {self._T_trip:.1f}s,"+\
              f"note that the maximal time to travel between region centers is {max_center_trip_time:.1f}s", flush=True)
        env.insert_timing_events(time_period=self._T_trip,
                                 identification=self._timing_event_identification)
        
        # get further thigns
        self._vehicle_ids = list(env.get_vehicles_ids())
        vehicle_capacities = []
        for vehicle_id in self._vehicle_ids:
            vehicle = self._env.get_vehicle(vehicle_id)
            vehicle_capacities.append(vehicle.max_passengers)
        assert np.all(np.array(vehicle_capacities) == vehicle_capacities[0]), \
            "The update functions assume vehicles with the same capacities. Can implement differently, but need to think a bit (brute force problem gets a bit bigger and need more information)."
        self._vehcile_capacity = vehicle_capacities[0]

        # generate target distribution
        self._target_dist = TargetDistribution(
            env = self._env,
            region_division=self._region_division,
            regionid_to_nodeindex=self._regionid_to_nodeindex,
        )
        
        # potentially plot it
        if RebalancingControllerTargetDist.PLOT_SAMPLE_TARGETDIST:
            self.plot_distribution(SimTime(60*60*13 + 60*37))

        # set up algorihtm
        init_values = np.zeros((self._region_division.num_regions(),))
        self._alg = RebalancingAlgorithm(
            vehicles_empty=init_values,
            spots=init_values,
            vehicle_capacity=self._vehcile_capacity,
            graph=self._region_division.region_graph,
            target_spot_distribution=init_values,
        )

        # set up metric
        self._metrics = RebalancingMetrics(
            region_division=self._region_division,
        )

    def get_timing_event_identification(self) -> uuid.UUID:
        return self._timing_event_identification
    
    def process_event(self,
                      event: Event,
                      store_rebalancing_metrics: bool) -> Action:
        """
        Processes an avent and generates an action  
        = Control Loop
        """

        assert isinstance(event,ControllerTimingTick), \
            "Rebalacing controller got something other than a timing tick, this is wrong!"
        if __debug__:
            RebalancingControllerTargetDist._debug_print(f"Got Timing Tick at {event.timepoint}")

        ### count amount of free seats and idling & free vehicles ###
        N_regions = self._region_division.num_regions()
        spots_val = np.zeros(N_regions,dtype=np.int_) #amount of spots per region (free and flexible)
        vehicles_vals = np.zeros(N_regions,dtype=np.int_) #amount of free and idling vehicles per region

        # deterime timepoint
        eval_timepoint = copy.copy(event.timepoint)
        # eval_timepoint.add_duration(SimDuration(self._T_trip)) #evaluate in the future! #TODO to implement this, need to also know amount of passengers in the future!
        
        # find relevant data of all relevant vehicle
        free_idling_vehicle_in_region = {key: [] for key in self._regionid_to_nodeindex} #what vehile (by id) is in this region
        for vehicle_id in self._vehicle_ids:
            vehicle = self._env.get_vehicle(vehicle_id)
            if vehicle.max_passengers == len(vehicle.passengers): #vehicle is not of interest if full
                continue
            # find location (or next location) of vehicle anbd corresponding region
            if vehicle.state == VehicleState.IDLING:
                location_id = vehicle.anchor_location
            else:
                location_id,_ = vehicle.traj.get_closest_point_in_time(time=eval_timepoint,in_future=bool)
            region_id = self._region_division.location_to_region[location_id]
            region_index = self._regionid_to_nodeindex[region_id]
            # write data
            spots_val[region_index] += vehicle.max_passengers - len(vehicle.passengers)
            if vehicle.state == VehicleState.IDLING:
                vehicles_vals[region_index] += 1
                free_idling_vehicle_in_region[region_id].append(vehicle)

        # update target distribution
        target_dist =  self._target_dist.get_target_dist(
                time=event.timepoint,
                sum_spots=np.sum(spots_val)
            )
        self._alg.update_target_dist(target_dist)
        # store values
        if store_rebalancing_metrics:
            self._metrics.add_record(
                timestamp=event.timepoint,
                spots=spots_val,
                empty_vehicles=vehicles_vals,
                target_distribution=target_dist,
            )

        if not RebalancingControllerTargetDist.DO_REBALANCING:
            return None

        # run single iteration
        scheduling_requests = self._alg.single_iteration(
            spots=spots_val,
            vehicles_empty=vehicles_vals,
            return_requests=True
        )

        if __debug__:
            RebalancingControllerTargetDist._debug_print(f"Have {len(scheduling_requests)} Scheduling Requests!")
            for request in scheduling_requests:
                RebalancingControllerTargetDist._debug_print(f"\tMove {request['amount']} from region {request['src']} --> {request['dst']}")

        ### translate results back to an action ###
        vehicle_plans = dict()
        vehicle_states = dict()
        for request in scheduling_requests:
            if request['amount'] == 0:
                continue
            amount = request['amount']
            src_id = self._nodeindex_to_regionid[request['src']]
            dst_id = self._nodeindex_to_regionid[request['dst']]
            src_loc = self._region_division.regions[src_id].central_location
            dst_loc = self._region_division.regions[dst_id].central_location
            assert len(free_idling_vehicle_in_region[src_id]) >= amount, \
                f"Do want to move {amount} empty and idling vehicles from region {src_id} but only have {len(free_idling_vehicle_in_region[src_id])} vehicles there!"
            for i in range(amount):
                vehicle_id = free_idling_vehicle_in_region[src_id][i].id
                vehicle_states[vehicle_id] = VehicleState.DRIVING
                vehicle_plans[vehicle_id] = VehiclePlan([
                    # VehiclePlanEntry(src_loc,set()),
                    VehiclePlanEntry(dst_loc,set())
                ])
        
        return Action(vehicle_plans=vehicle_plans,
                      vehicle_states=vehicle_states)
    
    def finalize_metrics(self):
        self._metrics.flush_to_disk()
        # NOTE: since all data is flushed to disk, just plotting what is left is a bit pointless
        
    def update_vehicle_plans(self,
                             vehicle_plans: dict[uuid.UUID, VehiclePlan]):
        """
        Update the vehicle plan if more than one controller is acting and this controller 
        needs to keep track of vehicle plans
        """
        pass

    def plot_distribution(self,
                          time: SimTime):
        """plot the target distribution at a certain time"""

        # build data to plot
        dist = self._target_dist.get_target_dist(time)
        data = {}
        for region_id, node_index in self._regionid_to_nodeindex.items():
            data[region_id] = dist[node_index]

        fig = plot_region(
            data=data,
            geo=self._env.get_geography(),
            regiondiv=self._region_division,
            title="Normalize Target Distribution",
            label="Probability",
            info=f"Time: {time}, Normalized to 1",
        )

        # save
        filename=f"out/rebalancing_targetdistribution.png"
        fig.savefig(filename, dpi=300)
        print(f"Saved Target Distribution plot to {filename}.", flush=True)

        # return fig
        return fig
    
    ### PRIVATE ###

    ### DEBUG ###
    def _debug_print(str: str):
        if RebalancingControllerTargetDist.DEBUG_PRINT:
            print("[RebalCtrDist] "+str, flush=True)


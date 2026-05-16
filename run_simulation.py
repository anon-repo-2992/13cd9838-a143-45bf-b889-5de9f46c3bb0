import time
import os
import pickle as pkl
import argparse
import numpy as np
from enum import IntEnum, auto

from simulation.environment import Environment
from simulation.geo import Geography
from simulation.visualization import EnvironmentVisualization
from simulation.environments import BieleGrid
from simulation.controllers import RandomTaxiController, IndecisiveController, \
    NearestTaxiController, MultiplePassengerController, CombinedController, \
    NovelTaxiController, RebalancingType
from simulation.controllers.rebalancing_controller import RebalancingController
from simulation.controllers.rebalancing_controller_targetdistribution import RebalancingControllerTargetDist
from simulation.utils.formathelper import FormatHelper
from simulation.environments import BieleGrid, ManGrid
from simulation.geographies import BieleGridGeography, ManGridGeography
from simulation.metrics.metric_master import MetricMaster
from simulation.geo import RegionDivision

class ControllerType(IntEnum):
    """Distinguish the type of controller for high level simulations"""

    REBALANCING_UNIFORM = auto()
    """NovelTaxiController + Rebalancing (to uniform distribution)"""

    REBALANCING_DEMAND = auto()
    """NovelTaxiController + Rebalancing (to target distribution)"""

    ASSIGNMENT = auto()
    """NovelTaxiController without any rebalancing/idling behavior"""

    ASSIGNMENT_MEAUSURE= auto()
    """NovelTaxiController without any rebalancing/idling behavior 
    but the spot distribution is measured with a non rebalancing uniform rebalancing controller"""

    ASSIGNMENT_WANDERING = auto()
    """NovelTaxiController + RandomRebalancingController = novel and after dropoff, cars randomly go around"""

    ASSIGNMENT_CLUSTERING = auto()
    """NovelTaxiController + ClusterRebalancingController"""

    TAXI_CLUSTERING = auto()
    """Taxi controller: Nearest Taxi + clustering"""

    TAXI = auto()
    """Vanilla Taxi controller: Nearest Taxi"""


def run_simulation(
        num_vehicles: int,
        vehcile_capacity: int,
        controller_type: ControllerType,
        num_hubs: int,
        communication_range_factor: float = 4.0,
        visualize: bool = False,
):
    """
    Function to Run a simulation
    """
    print("Running Simulation with...", flush=True)
    print(f"\tNumber of Vehicles: {num_vehicles}", flush=True)
    print(f"\tVehicle Capacity: {vehcile_capacity}", flush=True)
    print(f"\tUsing controller: {controller_type.name}", flush=True)

    ### SETTINGS
    NUM_VEHICLES = num_vehicles #DO USE ARGUMENT #only for manhattan environment, see below
    VEHICLE_CAPACITY = vehcile_capacity #DO USE ARGUMENT #only for manhattan environment, see below

    USE_BIELEGRID = True if visualize else False
    LOAD_MANGRID = True

    COMMUNICATION_RANGE_FACTOR = communication_range_factor #how much more the communication range should be than the maximal travel time between region centers

    PATH_REGIONDIVISION = 'data/region_division__mangrid_day.pkl' if not USE_BIELEGRID else None
    PATH_MANGRID = "data/ManGrid_env_day.pkl"

    sim_duration_s = 24*60*60 if not USE_BIELEGRID else (5*60 if visualize else 1*60*60) #simulation duration in simulation seconds (must be set correctly!)

    ### CLASS SESTTINGS
    Environment.DEBUG_PRINT = False
    Environment.SAVE_ENVIRONMENT = False
    Environment.DO_VISUALIZATION = True if visualize else False #enale for video, probably takes forever
    Environment.DO_PLOT = False
    BieleGrid.DEBUG_PRINT = False
    BieleGridGeography.DEBUG_PRINT = False
    ManGrid.DEBUG_PRINT = False
    ManGridGeography.DEBUG_PRINT = False
    EnvironmentVisualization.DEBUG_PRINT = False
    EnvironmentVisualization.DO_LIVE_VISUALIZATION = False
    Geography.DEBUG_PRINT = False

    RebalancingController.DEBUG_PRINT = False
    RebalancingController.DO_REBALANCING = True
    RebalancingController.PLOT_REGIONS = False
    RebalancingController.SAVE_REGION_PLOT = False
    RebalancingController.REGION_PATH = PATH_REGIONDIVISION #set to None to generate
    RebalancingControllerTargetDist.REGION_PATH = PATH_REGIONDIVISION
    if controller_type in [ControllerType.REBALANCING_DEMAND, ControllerType.REBALANCING_UNIFORM, ControllerType.ASSIGNMENT_MEAUSURE]:
        if args.rebal_activation is not None:
            RebalancingControllerTargetDist.ACTIVATION_PERIOD_S = args.rebal_activation
            RebalancingController.ACTIVATION_PERIOD_S = args.rebal_activation
    
    CombinedController.STORE_REBALANCINGMETRICS = True
    MetricMaster.COLLECT_COMPUTATION_METRICS = True
    MetricMaster.COLLECT_PASSENGER_METRICS = True
    MetricMaster.COLLECT_VEHICLE_METRICS = False
    ### END SETTINGS

    # set up environment
    if USE_BIELEGRID:
        env = BieleGrid(sim_duration_s=sim_duration_s,
                        vehicle_capacity=VEHICLE_CAPACITY,
                        num_vehicles=NUM_VEHICLES)
    elif LOAD_MANGRID:
        print("Loading Mangrid", flush=True)
        env:ManGrid = pkl.load(open(PATH_MANGRID, "rb"))
        print("reinit", flush=True)
        env.re_init(reset_vehicles=True, num_vehicles= NUM_VEHICLES, vehicle_capacity = VEHICLE_CAPACITY)
    else:
        env = ManGrid(num_vehicles=NUM_VEHICLES, vehicle_capacity=VEHICLE_CAPACITY)

    # set up controller
    if PATH_REGIONDIVISION is not None:
        with open(PATH_REGIONDIVISION, "rb") as f:
            region_division: RegionDivision = pkl.load(f)
    else:
        region_division = env.get_geography().get_regions(k_min=5)
    communication_range = region_division.get_max_center_trip_time()*COMMUNICATION_RANGE_FACTOR
    print(f"Set a communication range of {communication_range:.1f}s.", flush=True)
    if controller_type == ControllerType.ASSIGNMENT:
        controller = NovelTaxiController(
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller.set_communication_range(communication_range)

    elif controller_type == ControllerType.REBALANCING_UNIFORM:
        subcontroller = NovelTaxiController(
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller = CombinedController(
            main_controller=subcontroller, #change here to switch controller ;)
            env=env,
            rebalancing_type=RebalancingType.UNIFORM,
            num_regions_min=5 #the value of 20 was used for the manhatten grid
        )
        subcontroller.set_communication_range(communication_range)

    elif controller_type == ControllerType.ASSIGNMENT_MEAUSURE:
        RebalancingController.DO_REBALANCING = False
        subcontroller = NovelTaxiController(
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller = CombinedController(
            main_controller=subcontroller, #change here to switch controller ;)
            env=env,
            rebalancing_type=RebalancingType.UNIFORM,
            num_regions_min=5 #the value of 20 was used for the manhatten grid
        )
        subcontroller.set_communication_range(communication_range)

    elif controller_type == ControllerType.REBALANCING_DEMAND:
        subcontroller = NovelTaxiController(
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller = CombinedController(
            main_controller=subcontroller, #change here to switch controller ;)
            env=env,
            rebalancing_type=RebalancingType.TARGET_DIST,
            num_regions_min=5
        )
        subcontroller.set_communication_range(communication_range)

    elif controller_type == ControllerType.ASSIGNMENT_WANDERING:
        subcontroller = NovelTaxiController( #
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller = CombinedController(
            main_controller=subcontroller, #change here to switch controller ;)
            env=env,
            rebalancing_type=RebalancingType.RANDOM,
            num_regions_min=5 #the value of 20 was used for the manhatten grid
        )
        subcontroller.set_communication_range(communication_range)
    elif controller_type == ControllerType.ASSIGNMENT_CLUSTERING:
        subcontroller = NovelTaxiController( #
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller = CombinedController(
            main_controller=subcontroller, #change here to switch controller ;)
            env=env,
            rebalancing_type=RebalancingType.CLUSTER,
            num_regions_min=5,
            num_hubs=num_hubs,
        )
        subcontroller.set_communication_range(communication_range)
    elif controller_type == ControllerType.TAXI_CLUSTERING:
        subcontroller = NearestTaxiController( #
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
        controller = CombinedController(
            main_controller=subcontroller, #change here to switch controller ;)
            env=env,
            rebalancing_type=RebalancingType.CLUSTER,
            num_regions_min=5,
            num_hubs=num_hubs, 
        )
    elif controller_type == ControllerType.TAXI:
        controller = NearestTaxiController( #
            locations= env.get_location_ids(),
            vehicles=env.get_vehicles_ids(),
            geo=env.get_geography(),
            env=env
        )
    else:
        raise NotImplementedError(f"No Controller Implementation for choice {controller_type}.")

    # run simulation
    start_simualtion = time.perf_counter()
    start_env = start_simualtion
    i = 0
    while(1):
        # get event from environment OR next control time
        event = env.next_event()
        end_env = time.perf_counter()
        if i % 10000 == 0: #print every 10k events
            print(event.timepoint.get_humanreadable(), flush=True)
            i = 0
        #terminate once environment there is no more observations
        if event is None: 
            break

        # register time
        env.metric_master.register_env_computation(
            computation_time_s=end_env-start_env,
            simulation_timepoint=event.timepoint,
            realtime_timepoint_s=start_env-start_simualtion
        )

        # send to controller

        start_controller = time.perf_counter()
        action = controller.process_event(event)
        # action = novel_controller.process_event(event)
        end_controller = time.perf_counter()
        # register time
        env.metric_master.register_controller_computation(
            computation_time_s=end_controller-start_controller,
            simulation_timepoint=event.timepoint,
            realtime_timepoint_s=start_controller-start_simualtion
        )

        # give action back to environment
        start_env = time.perf_counter()
        env.register_action(action=action)
        i += 1

    end_simulation = time.perf_counter()
    duration = end_simulation-start_simualtion
    print(f"Done Running Simulation in {FormatHelper.format_time_duration(duration)}"+\
        f", ie. {sim_duration_s/duration:.1f} faster than real time.", flush=True)

    # finalize
    if type(controller) is CombinedController:
        controller.finalize()
    env.finalize()

    print("Finish Running Simulation", flush=True)

if __name__ == "__main__":
    # parsing arguments, then running a simulation
    parser = argparse.ArgumentParser(description="Simulation")

    parser.add_argument(
        "--vehicles",
        type=int,
        default=2000,
        help="Number of vehicles (default: 2000)"
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=4,
        help="Vehicle capacity (default: 4)"
    )
    parser.add_argument(
        "--controller",
        type=str,
        choices=["rebalancing","rebalancing_demand", \
                 "assign", "assign+wandering", "assign+clustering", "assign+measure",\
                    "taxi+clustering", "taxi"],
        default="assign",
        help="Controller type"
    )
    parser.add_argument(
        "--hubs",
        type=int,
        default=15,
        help="Number of hubs to choose from in the idling behavior"
    )
    parser.add_argument(
        "--rebal_activation",
        type=float,
        default=None,
        help="Activation Period of the Rebalancing, set to None to use maximal travel time between nodes (only for rebalancing controllers)"
    )
    parser.add_argument(
        "--comrange",
        type=float,
        default=4.0,
        help="Communication Range Factor: factor by which to scale the default communication range of the assignment controller, default = maximal time distance between central nodes of region"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Enable visualization and set all parameters s.t. have a 5min simulation with BieleGrid"
    )
    args = parser.parse_args()
    
    # change the type
    if args.controller == "rebalancing":
        ctrl_type = ControllerType.REBALANCING_UNIFORM
    elif args.controller == "rebalancing_demand":
        ctrl_type = ControllerType.REBALANCING_DEMAND
    elif args.controller == "assign":
        ctrl_type = ControllerType.ASSIGNMENT
    elif args.controller == "assign+measure":
        ctrl_type = ControllerType.ASSIGNMENT_MEAUSURE
    elif args.controller == "assign+wandering":
        ctrl_type = ControllerType.ASSIGNMENT_WANDERING
    elif args.controller == "assign+clustering":
        ctrl_type = ControllerType.ASSIGNMENT_CLUSTERING
    elif args.controller == "taxi+clustering":
        ctrl_type = ControllerType.TAXI_CLUSTERING
    elif args.controller == "taxi":
        ctrl_type = ControllerType.TAXI
    else:
        raise NotImplementedError(f"No Controller type for choice {args.controller}.")

    # run simulation
    run_simulation(
        num_vehicles=args.vehicles,
        vehcile_capacity=args.capacity,
        controller_type=ctrl_type,
        num_hubs=args.hubs,
        communication_range_factor=args.comrange,
        visualize=args.visualize,
    )
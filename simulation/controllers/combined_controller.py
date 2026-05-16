import uuid
from enum import IntEnum

from simulation.controller import Controller
from simulation.controllers.idling_controller import RandomRebalanceController, ClusteringRebalanceController
from simulation.controllers.rebalancing_controller import RebalancingController
from simulation.controllers.rebalancing_controller_targetdistribution import RebalancingControllerTargetDist
from simulation.environment import Environment
from simulation.core.action import Action, merge
from simulation.core.event import Event, ControllerTimingTick, PickupDropoff, VehicleArrival
from simulation.core.vehicle_plan import VehiclePlan

class RebalancingType(IntEnum):
    """Type of Rebalancing used in a combined controller"""
    RANDOM = 0
    UNIFORM = 1
    CLUSTER = 2
    TARGET_DIST = 3

class CombinedController(Controller):
    """
    Controller that has a main controller as well as a rebalancing component.

    Note: Only activates the rebalancing controller for the duration of the simulation.
          Afterwards only the main controller acts.

    Attributes
    ----------
    _main_controller: Controller
        main controller to handle everything besides rebalancing
    _rebalancing_controller: RebalancingController
        rebalancing controller
    _sim_duration_s: int
        Planned duration of the simulation = how long rebalancing is active
    """

    STORE_REBALANCINGMETRICS = True
    """Store the metrics collected by the rebalancing controller. If stored, also creates a plot."""

    def __init__(self,
                 main_controller: Controller,
                 rebalancing_type: RebalancingType,
                 env: Environment,
                 num_regions_min: int = 5,
                 num_hubs: int = 15):
        """
        Parameters
        ----------
        main_controller: Controller
            controller to handle all events that are not rebalancing
        env: Environment
            reference to environment
        rebalancing_type: RebalancingType
            what type of rebalancing controller is used
        num_regions_min: int
            minimal amount of regions
        num_hubs: int
            How many hubs to use (only relevant for the clustering rebalnce controller)
        """
        self._sim_duration_s: int = env.sim_duration_s

        # set up main controller
        self._main_controller = main_controller
        # set up rebalancing controller
        self.rebalancing_type = rebalancing_type
        if self.rebalancing_type == RebalancingType.RANDOM:
            self._rebalancing_controller = RandomRebalanceController(env=env)
        elif self.rebalancing_type == RebalancingType.TARGET_DIST:
            self._rebalancing_controller = RebalancingControllerTargetDist(env,num_regions_min)
        elif self.rebalancing_type == RebalancingType.UNIFORM:
            self._rebalancing_controller = RebalancingController(env=env,
                                                                 num_regions_min=num_regions_min)
        elif self.rebalancing_type == RebalancingType.CLUSTER:
            self._rebalancing_controller = ClusteringRebalanceController(env=env,
                                                                         num_regions_min= num_regions_min,
                                                                         num_hubs= num_hubs)
        else:
            raise ValueError()
        
    def process_event(self,
                      event: Event) -> Action:
        """
        Processes an avent and generates an action  
        = Control Loop
        """
        action = None
        if event is None:
            return action
        
        # do only do main controller if time is larger than the sim time
        if self._sim_duration_s <= event.timepoint.time_s:
            return self._main_controller.process_event(event)
        
        # normal loop
        if  self.rebalancing_type == RebalancingType.UNIFORM and \
            isinstance(event, ControllerTimingTick) and\
            event.identification == self._rebalancing_controller.get_timing_event_identification():
            
            action = self._rebalancing_controller.process_event(event, self.STORE_REBALANCINGMETRICS)
            #Sync vehicle Plans
            # return Action()
            if action is not None:
                self._main_controller.update_vehicle_plans(action.vehicle_plans)
            return action
        if  self.rebalancing_type == RebalancingType.TARGET_DIST and \
            isinstance(event, ControllerTimingTick) and\
            event.identification == self._rebalancing_controller.get_timing_event_identification():
            
            action = self._rebalancing_controller.process_event(event, self.STORE_REBALANCINGMETRICS)
            #Sync vehicle Plans
            # return Action()
            if action is not None:
                self._main_controller.update_vehicle_plans(action.vehicle_plans)
            return action

        action = self._main_controller.process_event(event=event)

        if self.rebalancing_type == RebalancingType.RANDOM \
            and isinstance(event, (PickupDropoff, VehicleArrival)):
            idle_action = self._rebalancing_controller.process_event(event)
            if idle_action is not None:
                self._main_controller.update_vehicle_plans(idle_action.vehicle_plans)
                return idle_action
            # action = merge(action1=action, action2=action) #NOT Needed since it should only be the vehicle in question so then new command should be to random move?
        if self.rebalancing_type == RebalancingType.CLUSTER\
            and isinstance(event, (PickupDropoff, VehicleArrival)):
            idle_action = self._rebalancing_controller.process_event(event)
            if idle_action is not None:
                self._main_controller.update_vehicle_plans(idle_action.vehicle_plans)
                return idle_action
                
        return action
    
    def update_vehicle_plans(self,
                             vehicle_plans: dict[uuid.UUID, VehiclePlan]):
        """
        Update the vehicle plan if more than one controller is acting and this controller 
        needs to keep track of vehicle plans
        """
        pass
    def finalize(self):
        """finalization hook, to be called _after_ simulation"""
        if not CombinedController.STORE_REBALANCINGMETRICS:
            return
    
        if self.rebalancing_type == RebalancingType.UNIFORM:
            self._rebalancing_controller.finalize_metrics()
        if self.rebalancing_type == RebalancingType.TARGET_DIST:
            self._rebalancing_controller.finalize_metrics()
            
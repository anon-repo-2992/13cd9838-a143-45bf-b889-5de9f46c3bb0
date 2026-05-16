import uuid
import warnings
import copy
from typing import Callable

from simulation.core.passenger import Passenger
from simulation.core.event import VehicleArrival
from simulation.core.vehicle_plan import VehiclePlan
from simulation.core.vehicle_trajectory import VehicleTrajectory
from simulation.core.vehicle_state import VehicleState
from simulation.utils.simtime import SimTime

class Vehicle:
    """
    A vehicle (think shared taxi/bus) in the system.

    Attributes
    ----------

    id: uuid.UUID
        ID of the vehicle
    max_passengers: int
        maximal amount of passengers in vehicle
    passengers: dict[uuid.UUID, Passenger]
        dict of all passengers currently in the vehicle
    state: VehicleState
        state of the vehicle i.e. driving or idling
    plan: VehiclePlan
        future plan of where vehicle should travel andtime pick up whom
    traj: VehicleTrajectory
        full location trajectory = path of locations that the vehicle will cross (only makes sense if vehilce is driving)
    anchor_location: uuid.UUID
        location of where vehicle is (idling) or driving from
    anchor_timepoint: SimTime
        timepoint of when vehicle swapped to current state at Anchor
    next_arrival_event: VehicleArrival
        next arrival event of this vehicle, none if there is not any

    """

    def __init__(self,
                 id: uuid.UUID,
                 max_passengers: int,
                 initial_location: uuid.UUID):
        # assign properties
        self.id: uuid.UUID = id
        self.max_passengers: int = max_passengers

        # fill data structures
        self.passengers: dict[uuid.UUID, Passenger] = dict()
        self.assigned_passengers: int = 0
        self.assigned_passengers_list: list[uuid.UUID] = [] # list of assigned passengers

#         #DEBUG
#         self.dropped:int = 0
#         self.next_event: Event = None # next event time, used for debugging
#         self.old_traj: list[tuple[uuid.UUID,SimTime]] = [] # old trajectory, used for debugging
#         self.last_clean_time: SimTime = SimTime(0.0) # last time the trajectory was cleaned up, used for debugging
#         # note: do not want to use set, as with dict we can find the passenger object by ID and then return it

        self.anchor_location = initial_location
        self.anchor_timepoint: SimTime = SimTime(0.0)
        self.state: VehicleState = VehicleState.IDLING #cars start idling
        self.plan: VehiclePlan = VehiclePlan() #empty plan
        self.traj: VehicleTrajectory = VehicleTrajectory() #empty trajectory

        self.next_arrival_event: VehicleArrival = None

    def arrive_at_location(self,
                           location: uuid.UUID,
                           arrival_time: SimTime) -> set[uuid.UUID]:
        """
        Arrive at a specific location, updates internal states

        -   cleans the trajectory
        -   asserts that arrving according to plan
        -   removes last anchor
        -   update anchor time
        -   sets the car to IDLING

        Parameters
        ----------
        location: uuid.UUID
            Location where the vehicle should arrive at
        arrival_time: SimTime
            Time when arrival happens

        Returns
        -------
        Passengers that are supposed to be picked up at arrival location according to plan
        """
        first_location,_ = self.traj.cleanup_traj(arrival_time) # cleanup the trajectory to only contain entries that are in the future/current location
        assert first_location == location, \
            f"Vehicle arrived at location which is not next trajectory point after cleanup, THIS SHOULD NOT OCCUR! clean up your cleanup function!"
        
        next_location = self.plan.get_next_location()
        assert next_location == location, \
            f"Vehicle arrived at location {location}" \
            +f"yet according to the vehicle plan it should go to {next_location}.\n"

        self.anchor_location = location
        self.anchor_timepoint = copy.copy(arrival_time)

        self.state = VehicleState.IDLING
        passengers = self.plan.advance_plan() # get the passengers that should be picked up at this location
        pass_copy = copy.deepcopy(passengers)
        for p in passengers:
            if p in self.passengers.keys():
                # print(f"Passenger already on board")
                pass_copy.remove(p)
            # DISABLED THIS PRINT AS IT IS ONLY RELEVANT FOR CONTROLLERS THAT USE THAT FIELD (and not a core funcitonality of the environment)
            # if p not in self.assigned_passengers_list:
                # print(f"Vehicle {self.id} tried to pick up passenger {p} that is not assigned to it. This should not happen!")
        #         passengers.remove(p) # remove passengers that are not assigned to this vehicle
        return pass_copy
            
    def dropoff_passengers(self,
                           location: uuid.UUID,
                           time: SimTime) -> list[uuid.UUID]:
        """
        Dropoff all passengers that want to go to the specified location

        Parameters
        ----------
        location: uuid.UUID
            Location where dropoff should be attempted
        time: SimTime
            Time of when the dropoff happened (to register in passenger)
        
        Returns
        -------
        list[uuid.UUID]
            List of passenger IDs that got dropped off, empty if nobody got dropped off
        """
        dropped_off = []
        for passenger in self.passengers.values():
            if passenger.location_dropoff == location:
                dropped_off.append(passenger.id)
                passenger.time_dropoff = SimTime(time.time_s)
        # delete values
        for id  in dropped_off:
            if id not in self.passengers:
                warnings.warn(f"Passenger with ID {id} not in vehicle's passenger list, cannot drop off.")
                continue
            del self.passengers[id]
            if len(self.assigned_passengers_list) != 0:
                """
                NOTE: this list is not used by the environment but by some controller
                THIS CODE SHOULD NOT BE HERE BUT IN THE CONTROLLER for a clean environment - controller separation...
                BUT it is here as clean code doesn't give any short term return :'( This if is just to catch the case
                when a controller is not using this list...
                """
                self.assigned_passengers_list.remove(id)

        # Remove any entries related to dropped off passengers
        self.assigned_passengers -= len(dropped_off) # NOT RELEVANT FOR CORE FUNCTIONALITY OF ENV
        
        return dropped_off
    
    def pickup_passengers(self,
                          passengers: list[Passenger],
                          time: SimTime):
        """
        Pick up the passengers given by the list with the vehicle, sets time of pickup

        Parameters
        ----------
        passenger: list[Passenger]
            List of passengers that should be picked up
            Throws error if list it too large
        time: SimTime
            When pickup happens
        """
        #assert dimensions
        assert len(passengers) <= self.max_passengers - len(self.passengers), \
                f"Want to pick up {len(passengers)} passengers, "\
                +f"but already have {len(self.passengers)} loaded and a "\
                +f"maximal capacity of {self.max_passengers}." #assertion for pickup size
        #set time and pick up
        for passenger in passengers:
            passenger.time_pickup = SimTime(time.time_s) #set pickup time
            self.passengers[passenger.id] = passenger
    
    def update_vehicle_plan(self,
                            vehicle_plan: VehiclePlan):
        """
        Update the vehicle plan by doing a deepcopy as given. Assumes that it is correct.

        Note: does a deepcopy to not have unwanted sideeffects by the objects 
              in the action being altered by the controller

        Parameters
        ----------
        vehicle_plan: VehiclePlan
            new vehicle plan
        """
        copied_vehicleplan = copy.deepcopy(vehicle_plan)
        self.plan = copied_vehicleplan
    
    def update_vehicle_traj(self,
                            func_get_traj: Callable[[list[uuid.UUID]],None],
                            time: SimTime = None):
        """
        Update the trajectory based on the stored vehicle plan 
        and the anchor time (= assume starting to drive there)

        To enable hotswap updates a time can be passed from which the trajectory
        should be updated

        Note: a function handle is passed s.t. there are no circulat imports as
              the geography class needs to know about Vehicle Trajectories too

        Parameters
        ----------
        func_get_traj: Callable[[list[uuid.UUID]],None]
            geography class to calculate the reference trajectory
        time: SimTime
            (optinal) time to update trajectory from, usueful if
            part of the trajecotry should be kept e.g. during hotswap
        """
        if time is None:
            time = self.anchor_timepoint

        arrival_location, arrival_time = self.get_next_location_in_traj(time)
        if arrival_location is None:
            arrival_location = self.anchor_location
            arrival_time = self.anchor_timepoint

        location_ids = [arrival_location] + self.plan.get_plan_locations()
        
        new_traj = func_get_traj(location_ids)
        self.traj.update(new_traj,arrival_time)
    
    def get_next_location_in_traj(self,
                                  time: SimTime) -> tuple[uuid.UUID,SimTime]: 
        """
        Get the current location based on the trajectory of the vehicle at a specific time

        If the vehicle is idling, this is the anchor time.
        If the trajectory is empty, the anchor point and the current time is returned.
        If in this sime time nothing is reached, a None obj is passed

        Note: in the original implementation this also did a cleanup of the trajectory. 
        This is not perserved as with this new implementation it can also be called when 
        the time is not the latest simtime

        Parameters
        ----------
        time: SimTime
            time of interest

        Returns
        -------
        next location and the time when there as a tuple
        """
        if self.state == VehicleState.IDLING \
            or self.traj.get_num_entries() == 0: # if idling or no trajectory, return the anchor location and current time
            return self.anchor_location,time 
        return self.traj.get_closest_point_in_time(time=time)
           
    def update_vehicle_state(self,
                             new_state: VehicleState,
                             sim_time: SimTime) -> uuid.UUID:
        """
        Process vehicle states, potentially adjust anchor time
        and returns data for a new event (if needed)

        Parameters
        ----------
        new_state: VehicleState
            new desired state
        sim_time: SimTime
            time when this state change happened

        Returns
        -------
        location: uuid.UUID
            new location where this vehicle will drive to!
            None if it wont cause a VehicleArrival Event eventually
        """
        old_state = self.state
        if new_state is old_state:
            return None

        res = None
        if old_state is VehicleState.IDLING and new_state is VehicleState.DRIVING:
            # IDLING --> DRIVING
            # print(f"Vehicle {self.id} is driving")
            self.anchor_timepoint = copy.copy(sim_time)
            res = self.plan.get_next_location()
        else:
            raise NotImplementedError(f"A transition from {old_state} to {new_state} is "+
                                        f"NOT implemented. Before implementing it, think if it should be "+
                                        "implemnted or if the validation needs to be extended.")

        # set new state
        self.state = new_state

        return res
    
    ### QUESTIONABLE FUNCTIONS
   
    def assign_passenger(self,passenger:uuid.UUID): # NOT RELEVANT FOR CORE FUNCTIONALITY OF ENV
        self.assigned_passengers += 1
        self.assigned_passengers_list.append(passenger)


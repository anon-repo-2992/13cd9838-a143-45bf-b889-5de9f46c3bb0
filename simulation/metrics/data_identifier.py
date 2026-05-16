from enum import Enum, auto

class DataIdentifier(Enum):
    """Enumerated Type to describe different data which can be obtained by metrics"""

    PASSENGER_RECORDED_TRIP_DURATION = auto()
    """passenger records of how long each trip lasted"""

    PASSENGER_MINIMAL_TRIP_DURATION = auto()
    """passenger records of the minimal time of each trip"""

    PASSENGER_RECORDED_WAITING_TIME = auto()
    """passenger records of how long each passenger had to wait"""

    PASSENGER_RECORDED_REQUEST_SUBMITTING_TIME = auto()
    """passenger record of when the request was submitted in simulation time [s]"""

    PASSENGER_RECORDED_RIDE_START_TIME = auto()
    """passenger record of when the ride started in simulation time [s]"""

    PASSENGER_RECORDED_RIDE_END_TIME = auto()
    """passenger record of when the ride ended (=passenger at destination) in simulation time [s]"""

    PASSENGER_TRIP_OPTIMALITY_NO_WAITING_TIME = auto()
    """passenger records of how optimal the trip duration was (without waiting times), a factor >= 1"""

    PASSENGER_TRIP_OPTIMALITY_WITH_WAITING_TIME = auto()
    """passenger records of how optimal the trip duration was with waiting times, a factor >= 1"""

    PASSENGER_PICKUP_COORDINATES = auto()
    """passenger records of the X/Y pickup coordinates; shape (2, num_records)"""

    PASSENGER_DROPOFF_COORDINATES = auto()
    """passenger records of the X/Y dropoff coordinates; shape (2, num_records)"""

    PASSENGER_PICKUP_LOCATION_IDS = auto()
    """list of all UUIDs of pickup locations"""

    PASSENGER_DROPOFF_LOCATION_IDS = auto()
    """list of all UUIDs of dropoff locations"""

    PASSENGER_MASK_SERVED = auto()
    """mask of all passengers that were served
    
    WARNING: Do ensure that the flag to return all data is set correctly (False)"""

    PASSENGER_MASK_TIMEOUT = auto()
    """mask of all passengers that timed out
    
    WARNING: Do ensure that the flag to return all data is set correctly (False)"""


    VEHICLE_NUM_VEHICLE_DRIVING_AT_TIME = auto()
    """vehicle records of how many vehciles are driving at a certain time"""

    VEHICLE_NUM_VEHICLE_IDLING_AT_TIME = auto()
    """vehicle records of how many vehciles are idling at a certain time"""

    VEHICLE_NUM_PASSENGER_RIDING_AT_TIME_TOTAL = auto()
    """vehicle records of how many passengers are riding in all vehicles at a certain time"""

    VEHICLE_NUM_PASSENGER_IN_VEHICLE_AT_TIME_TOTAL = auto()
    """vehicle records of how many passengers are in all vehicles at a certain time (regardless what vehicle is doing)"""
    
    VEHICLE_NUM_PASSENGER_IN_VEHICLE_AT_TIME_PER_VEHICLE = auto()
    """vehicle records of how many passengers are in all vehicles at a certain time 
    (regardless what vehicle is doing) per vehicle
    
    Format: [vehicle, Timepoint] -> nuimber of passengers there"""

    VEHCILE_TIME_IN_MODE_PER_VEHICLE = auto()
    """Total summed time each vehicle is a certain mode. 
    A mode goes from 0 to 2*#Pm+1 where #Pm denotes the maximum amount of passengers of a vehicle
    mode 0-#Pm ... vehicle is idling with mode passengers on board
    mode #PM+1-#PM+2 ... vehilce is driving with mode-(#PM+2) passenmgers on board
    
    Format: [Vehicle, Mode] -> time in there"""

    LOCATION_WAITING_PASSENGERS_AT_TIME_TOTAL = auto()
    """amount of passengers waiting at locations at a certain time, summed over all locations"""


    CALCULATION_CONTROLLER_TIME_AT_SIM_TIME = auto()
    """how long the controller took to compute something at the sim time, all in s
    
    Format (simulation time, computation time)"""

    CALCULATION_CONTROLLER_TIME_AT_REAL_TIME = auto()
    """how long the controller took to compute something at the real time, all in s
    
    Format (real time, computation time)"""

    CALCULATION_CONTROLLER_REALTIME_VS_SIMTIME = auto()
    """at a certain controller computation: what was the real time vs. the sim time, all in s
    
    Format (real time, sim time)"""

    CALCULATION_CONTROLLER_TIMES = auto()
    """controller calculation times in s"""

    CALCULATION_ENVIRONMENT_TIME_AT_SIM_TIME = auto()
    """how long the environment took to compute something at the sim time, all in s
    
    Format (simulation time, computation time)"""

    CALCULATION_ENVIRONMENT_TIME_AT_REAL_TIME = auto()
    """how long the environment took to compute something at the real time, all in s
    
    Format (real time, computation time)"""

    CALCULATION_ENVIRONMENT_REALTIME_VS_SIMTIME = auto()
    """at a certain environment computation: what was the real time vs. the sim time, all in s
    
    Format (real time, sim time)"""

    CALCULATION_ENVIRONMENT_TIMES = auto()
    """environment calculation times in s"""
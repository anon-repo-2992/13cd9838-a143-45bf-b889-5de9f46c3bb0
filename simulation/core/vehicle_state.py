from enum import IntEnum

class VehicleState(IntEnum):
    """
    Enumerated Type to describe the state of the vehicle

    Attributes
    ----------
    IDLING
        Vehicle is idling = not moving. Stays by convetion at first entry of trajectory
    DRIVING
        Vehicle is driving. Is by convention somewhere between first and second entry of trajectory
    IDLE_TRAVLE
        Vehicle is idle but traveling to a different location. This is used for when the vehicle is not currently serving a request but is moving to a different location, for example to rebalance or to pick up a request
    """
    IDLING = 0
    DRIVING = 1
    # IDLE_TRAVLE = 2 #TODO: Justify use case
from abc import ABC, abstractmethod
import uuid

from simulation.core.action import Action
from simulation.core.event import Event
from simulation.core.vehicle_plan import VehiclePlan

class Controller(ABC):
    """
    Interface for a controller
    """

    @abstractmethod
    def process_event(self,
                      event: Event) -> Action:
        """
        Processes an avent and generates an action  
        = Control Loop
        """
        raise NotImplementedError("Implement in subclass!")
    @abstractmethod
    def update_vehicle_plans(self,
                             vehicle_plans: dict[uuid.UUID, VehiclePlan]):
        """
        Update the vehicle plan if more than one controller is acting and this controller 
        needs to keep track of vehicle plans
        """
        raise NotImplementedError("Implement in subclass")
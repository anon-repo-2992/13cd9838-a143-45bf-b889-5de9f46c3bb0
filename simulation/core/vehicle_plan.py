import uuid
from dataclasses import dataclass
import copy

@dataclass
class VehiclePlanEntry:
    """
    Entry of a vehicle plan
    
    Attributes
    ----------
    location: uuid.UUID
        Location this entry refers too
    pasenger_ids: set[uuid.UUID]
        Set of passengers that ought to be picked up at this location
    
    """
    location: uuid.UUID
    passenger_ids: set[uuid.UUID]

class VehiclePlan:
    """
    Store plan of a vehicle i.e. where to go and who to pick up there

    Attributes
    ----------
    _entries: list[VehiclePlanEntry]
        (private) entries of the vehicle plan; order of list is order in which
        vehicle plans to drive
    """

    def __init__(self,
                 entries: list[VehiclePlanEntry]= []):
        self._entries: list[VehiclePlanEntry] = copy.deepcopy(entries) #this needs to be copied, otherwise they all have the same entry list

    def __deepcopy__(self, memo):
        copied_entries = copy.deepcopy(self._entries, memo)
        return VehiclePlan(copied_entries)
    
    def __str__(self):
        return "\n".join(f"{i}: {str(obj)}" for i, obj in enumerate(self._entries))
    def __repr__(self):
        return str(self)
    
    def get_passengers_at_location(self,
                                   location: uuid.UUID) -> set[uuid.UUID]:
        """Returns the set of passengers that ought to be picked up at given location"""
        for entry in self._entries:
            if entry.location == location:
                return entry.passenger_ids
        return []
    
    def get_plan_locations(self) -> list[uuid.UUID]:
        """Returns a list of only the locations"""
        return [entry.location for entry in self._entries]
    
    def get_next_location(self) -> uuid.UUID:
        """Return only next location, None if thee is none"""
        if len(self._entries) == 0:
            return None
        return self._entries[0].location
    
    def advance_plan(self) -> set[uuid.UUID]:
        """advanced plan by one step i.e. removes the first entry if present
        
        return the passengers that should be picked up there"""
        if len(self._entries) == 0:
            return set()
        # debugList = []
        # for entry in self._entries:
        #     if not debugList.__contains__(entry.passenger_ids):
        #         debugList.append(entry.passenger_ids)
        #     # debugList = list(set(debugList)) # make sure it is a set
        #     if len(debugList) > 3:
        #         warnings.warn(f"VehiclePlan has more than 3 entries with passengers: {debugList}")
        passengers = self._entries[0].passenger_ids

        del self._entries[0]
        return passengers
    
    def squish_plan(self):
        """
        Squish plan by combining entries that have the same location that are back to back
        """
        if len(self._entries) < 2:
            return
        i = 0
        while(1):
            if self._entries[i].location == self._entries[i+1].location:
                # combine entries
                self._entries[i].passenger_ids = \
                    self._entries[i].passenger_ids | self._entries[i+1].passenger_ids
                del self._entries[i+1]
            elif self._entries[i+1].passenger_ids == set():
                del self._entries[i+1] # remove empty entries
            else:
                i += 1
            if i >= len(self._entries) - 1: # if we are at the end, stop
                break

    def get_all_passengers(self) -> set[uuid.UUID]:
        """Return all passengers ID present in the vehicle plan"""
        res = set()
        for entry in self._entries:
            res = res | entry.passenger_ids
        return res
    
    def extend(self,
               entries: list[VehiclePlanEntry],
               from_beginning: bool = False):
        """Extend the vehicle plan with the following entries at the end
        
        can flip flag to insert from the left"""
        if from_beginning:
            self._entries = entries + self._entries
        else:
            self._entries.extend(entries)

    def append(self,
               entry: VehiclePlanEntry):
        """Append a single entry to the vehicle plan"""
        self._entries.append(entry)
    
    def remove(self,
               entry: VehiclePlanEntry):
        self._entries.remove(entry)

    def insert(self,
               index: int,
               entry: VehiclePlanEntry):
        """Insert a single entry at the beginning of the vehicle plan"""
        self._entries.insert(index, entry)

    def modify(self, entries: list[VehiclePlanEntry]):
        """
        Modify the vehicle plan with the following entries, replacing the current entries
        """
        self._entries = copy.deepcopy(entries)
import uuid
import copy

from simulation.utils.simtime import SimTime, SimDuration

class VehicleTrajectory:
    """
    Class storing what locations the vehicle will be at in the future

    Note: compared to the vehicle plan, this also stores the location where nothing happens

    Attributes
    ----------
    _traj: list[tuple[uuid.UUID,SimTime]]
        (private) Trajectory which locations the vehicle will traverse at which time

        _Note_: Relation to Plan
        The trajectory is all the locations in order to achieve the plan, whereas 
        the plan is only the points at which passengers will be picked up or dropped off
    """

    def __init__(self):
        self._traj: list[tuple[uuid.UUID,SimTime]] = [] #empty traj

    def __str__(self):
        return "\n".join(f"{i}: {str(obj)}" for i, obj in enumerate(self._traj))
    def __repr__(self):
        return str(self)

    def update(self,
               traj: list[(uuid.UUID, SimDuration)],
               start_time: SimTime):
        """
        Update the trajectory of the vehicle'

        Parameters
        ----------
        traj: list[(uuid.UUID, SimDuration)]
            New Trajectory that will be added, where each item tells how long it 
            takes to reach this point from the previous point
        start_time: SimTime
            Start time when vehicle starts driving at the first location
        """
        self._traj = traj #note: her the attribute has Durations and not Times in the 2nd field. This is overwritten further down
        if len(traj) == 0: #if no trajectory needs to be added, return
            return
        
        self._traj[0] = (self._traj[0][0],copy.copy(start_time)) #set the first entry to the start time
        for i in range(1,len(self._traj)):
            # set the time of the trajectory points to be relative to the start time
            trajpt = self._traj[i]
            self._traj[i] = (trajpt[0],
                             SimTime(trajpt[1].duration_s + self._traj[i-1][1].time_s))
        return
    
    def get_closest_point_in_time(self,
                                  time: SimTime,
                                  in_future: bool = True) -> tuple[uuid.UUID, SimTime]:
        """
        Return the next (=future (default) or past) point (a location and a corresponding time)
        given the reference time.

        Parameters
        ----------
        time: SimTime
            time that is refered to
        in_futre: bool
            true (default) to refer to the future, false to refer to the past

        Returns
        -------
        Found tuple of location and time in trajectory, a tuple of none if nothing found
        """
        if in_future:
            return next((trajpt for trajpt in self._traj if trajpt[1] >= time)
                        ,(None,None))
        else:
            last = (None, None)
            for trajpt in self._traj:
                if trajpt[1] >= time:
                    break
                last = trajpt
            return last

    def get_time_of_arrival(self,
                            location: uuid.UUID) -> SimTime:
        """
        Obtain the time when a vehicle will be at a certain location

        Parameters
        ----------
        location: uuid.UUID
            desired location (must be valid and within the trajectory)
        
        Returns
        -------
        SimTime when there. None if never reaching
        """
        point = next((trajpt for trajpt in self._traj if trajpt[0] == location),
                     (None,None))
        return point[1]
    
    def get_time_range(self) -> tuple[SimTime,SimTime]:
        """
        Return the minimal and maximal time present in the trajectory.
        None if the the trajectory is empty
        """
        if len(self._traj) == 0:
            return (None,None)
        return (self._traj[0][1],self._traj[-1][1])

    def cleanup_traj(self,
                     time:SimTime) -> tuple[uuid.UUID,SimTime]:
        """
        Cleanup the trajectory of the vehicle to only contain entries that 
        are in the future as well as the current location

        Note: should only be called when the anchor is set.

        Parameters
        ----------
        time: SimTime
            current time, cleanup until then

        Returns
        -------
        tuple[uuid.UUID,SimTime]
            Tupel of what is now the first element, None elements if this is empty
        """
        if len(self._traj) == 0:
            return (None,None)

        for i in range(len(self._traj)):
            if self._traj[i][1] >= time:
                self._traj = self._traj[i:] # keep the rest of the trajectory
                break # as the trajectory is ordered, we can stop here
            if i == len(self._traj)-1:
                self._traj = []
                return (None,None)
        return self._traj[0]
        
    def get_num_entries(self) -> int:
        """return the amount of entries in the trajectory"""
        return len(self._traj)
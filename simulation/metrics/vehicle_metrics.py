import uuid
import numpy as np
import h5py
from pathlib import Path

from simulation.core.vehicle_state import VehicleState
from simulation.metrics.data_identifier import DataIdentifier
from simulation.utils.formathelper import FormatHelper

class VehicleRecord:
    """
    Store a vehicle record (corresponding to a specific time) for either state or num passenger

    Attributes
    ----------
    record: np.ndarray
        records for each vehicle
    """
    def __init__(self,
                 num_vehicles: int = None,
                 value: int = None,
                 index: int = None,
                 last_record: 'VehicleRecord' = None):
        """
        either: create a new record based on the last record and update the value and index

        or: creae a new record and fill it with the value
        """
        # build record
        if last_record is None:
            assert num_vehicles is not None and value is not None, \
                "need to know how large the record is somehow and what to put in it"
            record = np.full(num_vehicles,
                             value,
                             dtype=np.int_)
        else:
            record = last_record.record.copy()

        # update value
        if value is not None and index is not None:
            record[index] = value

        #store record
        self.record = record

    def adjust(self,
               value: int,
               index: int):
        """adjust the value at index"""
        self.record[index] = value

class VehicleMetrics:
    """
    Manages Vehicle metrics

    Attributes
    ----------
    _timepoints: list[float]
        points where there is recordings, time in s from start
    _vehicle_id_index: dict[uuid.UUID, int]
        index mapping the vehicle id --> index in storage
    _vehicle_state_records: list[VehicleRecord]
        vehicle state records
    _vehicle_nump_records: list[VehicleRecord]
        vehicle passenger number records

    _waiting_passengers: list[int]
        amount of passengers waiting in total
    _timepoints_waiting_passengers: list[float]
        times corresponding to amount of passengers waiting

    _data_matrix_vehicle_state_cache: np.ndarray
        data matrix to store the vehicle state records, access via function to rebuild on demand
        row: vehicle (as in index), column: time
    _data_matrix_vehicle_nump_cache: np.ndarray
        data matrix to store the vehicle number of passengers records, access via function to rebuild on demand
        row: vehicle (as in index), column: time

    _flushdir: str
        directory to flush to
    _total_vehicle_records_flushed: int
        amount of vehicle records flushed in total
    _total_waitpass_records_flushed: itn
        amount of waitning passengers records flushed in total
    """

    DO_FLUSH_TO_DISK = True
    """Enable/Disable flushing to disk"""

    NUM_RECORDS_TILL_FLUSH = 1000
    """Number of vehcile entries until flushed.
    Note that the waiting passengers do not trigger a flush but are flushed wiht it"""

    _HDF5_GROUP_VEHICLE = "vehicles"
    _DATASET_VEHICLE_STATE = "vehicle_state"
    _DATASET_VEHICLE_NUMP = "vehicle_numpassengers"
    _DATASET_VEHICLE_TIME = "vehicle_times"
    _HDF5_GROUP_WAITINGPASS = "waiting_passengers"
    _DATASET_WPASS_VALUES = "wpass_values"
    _DATASET_WPASS_TIMES = "wpass_times"

    def __init__(self,
                 vehicle_ids: set[uuid.UUID],
                 flushdir: str,):
        "stores an initial value at the convention start (idle, no passenger)"
        self._timepoints: list[float] = [0.0]
        
        # generate index
        self._vehicle_id_index = {
            id: i
            for i, id in enumerate(list(vehicle_ids))
        }

        self._vehicle_state_records: list[VehicleRecord] = [
            VehicleRecord(num_vehicles=len(self._vehicle_id_index),
                          value=int(VehicleState.IDLING))
        ]
        self._vehicle_nump_records: list[VehicleRecord] = [
            VehicleRecord(num_vehicles=len(self._vehicle_id_index),
                          value=int(0))
        ]
        self._waiting_passengers: list[int] = [0]
        self._timepoints_waiting_passengers: list[float] = [0.0]

        # set up empty data matrices
        self._data_matrix_vehicle_state_cache: np.ndarray = None
        self._data_matrix_vehicle_nump_cache: np.ndarray = None

        self._flushdir = flushdir

        self._total_vehicle_records_flushed = 0
        self._total_waitpass_records_flushed = 0

    def __str__(self):
        # get data
        data_modes = self.get_vehicle_data(DataIdentifier.VEHCILE_TIME_IN_MODE_PER_VEHICLE)
        data_modes_avg = np.mean(data_modes,0)
        time_idle = data_modes_avg[0]
        time_active = sum(data_modes_avg) - time_idle
        total_time = np.sum(data_modes_avg)
        data_mode_raw = self._get_data_matrix_vehicle_state()*self._get_data_matrix_vehicle_state()
        terminated = np.all(data_mode_raw[:,-1] == 0)
        # formulate string
        return f"Vehicle Data:\n"+\
            f"\tTerminal State is all Idling: {'YES' if terminated else 'NO'}\n"+\
            f"\tActivity Share:\n"+\
            f"\t\tmean riding time: {f"{100*time_active/total_time:.1f}% ({FormatHelper.format_duration_min_s(time_active)})" if total_time != 0 else "?"}\n"+\
            f"\t\tmean idling time: {f"{100*time_idle/total_time:.1f}% ({FormatHelper.format_duration_min_s(time_idle)})" if total_time != 0 else "?"}\n"
    def __repr__(self):
        return str(self)

    def add_record(self,
                   time_s: float,
                   state_old: VehicleState,
                   state_new: VehicleState,
                   num_p_old: int,
                   num_p_new: int,
                   vehicle_id: uuid.UUID):
        """
        Add a record of either a state or a passenger difference to the records

        Note: only changes the variables where there is actually a difference,
              all other values are just copied from the last timestep
        """

        is_state = state_new != state_old
        is_num_p = num_p_new != num_p_old

        if not is_state and not is_num_p: #no change
            return
        
        # ensure that time is monotone and see whether only need to add
        assert self._timepoints[-1] <= time_s, \
            f"Time is monotone! Wanted to add something at timepoint {time_s}s but already have something at {self._timepoints[-1]}s"
        # find right ID
        index_vehicle = self._vehicle_id_index[vehicle_id]

        # assert that old value is actually in there
        if is_state:
            assert  self._vehicle_state_records[-1].record[index_vehicle] == state_old, \
                f"Oh no, old state should be {state_old} according to call but stored {self._vehicle_state_records[-1].record[index_vehicle]}..."
        if is_num_p:
            assert  self._vehicle_nump_records[-1].record[index_vehicle] == num_p_old, \
                f"Oh no, old numper of passenger should be {num_p_old} according to call but stored {self._vehicle_nump_records[-1].record[index_vehicle]}..."

        # if time point is already present, just add
        if  self._timepoints[-1] == time_s:
            if is_state:
                self._vehicle_state_records[-1].adjust(value=int(state_new),index=index_vehicle)
            if is_num_p:
                self._vehicle_nump_records[-1].adjust(value=num_p_new,index=index_vehicle)
            return
        
        # build new record
        if is_state:
            record_state = VehicleRecord(
                value=int(state_new),
                index=index_vehicle,
                last_record=self._vehicle_state_records[-1]
            )
        else:
            record_state = VehicleRecord(last_record=self._vehicle_state_records[-1])

        if is_num_p:
            record_passenger = VehicleRecord(
                value=num_p_new,
                index=index_vehicle,
                last_record=self._vehicle_nump_records[-1]
            )
        else:
            record_passenger = VehicleRecord(last_record=self._vehicle_nump_records[-1])

        # add new records
        self._vehicle_state_records.append(record_state)
        self._vehicle_nump_records.append(record_passenger)
        self._timepoints.append(time_s)

        # check flushing
        if VehicleMetrics.DO_FLUSH_TO_DISK and\
            (len(self._vehicle_state_records) >= VehicleMetrics.NUM_RECORDS_TILL_FLUSH or\
             len(self._vehicle_nump_records) >= VehicleMetrics.NUM_RECORDS_TILL_FLUSH):
            self.flush_to_disk(flush_all=False)

    def add_record_waiting(self,
                           time_s: float,
                           delta: int):
        """
        add a record of how much the total amount of passengers waiting
        at time_s changed

        Note:
        -   decided to not store this for each location as this is hardly needed
            if it is needed, it can be implemented with a VehicleRecord as well!
        -   this is a seperate function from `add_record()` as the time steps do 
            not necessarily need to be the same as
            multiplication with vehicle states or amount of ppeople in vehicle 
            simpy does not make sense
        """
         # ensure that time is monotone
        assert self._timepoints_waiting_passengers[-1] <= time_s, \
            f"Time is monotone! Wanted to add something at timepoint {time_s}s but already have something at {self._timepoints_waiting_passengers[-1]}s"
        
        # see if only need to update
        if self._timepoints_waiting_passengers[-1] == time_s:
            self._waiting_passengers[-1] += delta
            return
        
        self._waiting_passengers.append(self._waiting_passengers[-1]+delta)
        self._timepoints_waiting_passengers.append(time_s)

        
    def _get_data_matrix_vehicle_state(self) -> np.ndarray:
        """Returns the data matrix for vehicle states by building it in case there are more records available"""
        if self._data_matrix_vehicle_state_cache is not None \
            and self._data_matrix_vehicle_state_cache.shape[1] == len(self._timepoints):
            return self._data_matrix_vehicle_state_cache
        
        #rebuild cache
        res = np.empty((len(self._vehicle_id_index),len(self._timepoints)))
        for i, record in enumerate(self._vehicle_state_records):
            res[:,i] = record.record
        self._data_matrix_vehicle_state_cache = res
        return res
    
    def _get_data_matrix_vehicle_nump(self) -> np.ndarray:
        """Returns the data matrix for vehicle number of passengers by building it in case there are more records available"""
        if self._data_matrix_vehicle_nump_cache is not None \
            and self._data_matrix_vehicle_nump_cache.shape[1] == len(self._timepoints):
            return self._data_matrix_vehicle_nump_cache
        
        #rebuild cache
        res = np.empty((len(self._vehicle_id_index),len(self._timepoints)))
        for i, record in enumerate(self._vehicle_nump_records):
            res[:,i] = record.record
        self._data_matrix_vehicle_nump_cache = res
        return res
    
    ### DATA RETURNING FUNCTIONS

    def get_vehicle_time_data(self,
                              identifier: DataIdentifier) -> tuple[np.ndarray,np.ndarray]:
        """
        Returns the specified data pair: Time Values (in s) and specified data
        """
        time = np.array(self._timepoints)
        data = None
        num_data_points = -1

        # check assumptions about state that are exploited here
        assert int(VehicleState.DRIVING) == 1, "Oh no, this is needed here!"
        assert int(VehicleState.IDLING) == 0, "Oh no, this is needed here!"

        if identifier == DataIdentifier.VEHICLE_NUM_VEHICLE_DRIVING_AT_TIME:
            data = np.sum(self._get_data_matrix_vehicle_state(),0)
            num_data_points = len(data)
        elif identifier == DataIdentifier.VEHICLE_NUM_VEHICLE_IDLING_AT_TIME:
            data = len(self._vehicle_id_index) \
                    -  np.sum(self._get_data_matrix_vehicle_state(),0)
            num_data_points = len(data)
        elif identifier == DataIdentifier.VEHICLE_NUM_PASSENGER_IN_VEHICLE_AT_TIME_TOTAL:
            data = np.sum(self._get_data_matrix_vehicle_nump(),0)
            num_data_points = len(data)
        elif identifier == DataIdentifier.VEHICLE_NUM_PASSENGER_RIDING_AT_TIME_TOTAL:
            nump = self._get_data_matrix_vehicle_nump()
            state = self._get_data_matrix_vehicle_state()
            data = np.sum(nump*state,0) #this is elementwise and works due to the assumptions
            num_data_points = len(data)
        elif identifier == DataIdentifier.VEHICLE_NUM_PASSENGER_IN_VEHICLE_AT_TIME_PER_VEHICLE:
            data = self._get_data_matrix_vehicle_nump()
            num_data_points = data.shape[1]
        elif identifier == DataIdentifier.LOCATION_WAITING_PASSENGERS_AT_TIME_TOTAL:
            data = np.array(self._waiting_passengers)
            num_data_points = len(data)
            time = np.array(self._timepoints_waiting_passengers)
        else:
            raise NotImplementedError(f"Did not implement getting data from the vehcile metrics with time data with the identifier {identifier}")
        
        #assert that the sizes are right
        assert len(time) == num_data_points, \
            f"Houston, we got data of different length: {len(time)} timepoints vs. {num_data_points} datapoints (also check if the number of data points was calculated correctly...)."

        return time, data
    
    def get_vehicle_data(self,
                         identifier: DataIdentifier) -> np.ndarray:
        """
        Returns the specified data (data not related to time)
        """

        # check assumptions about state that are exploited here
        assert int(VehicleState.DRIVING) == 1, "Oh no, this is needed here!"
        assert int(VehicleState.IDLING) == 0, "Oh no, this is needed here!"

        if identifier == DataIdentifier.VEHCILE_TIME_IN_MODE_PER_VEHICLE:
            # prepare values
            nump = self._get_data_matrix_vehicle_nump()
            state = self._get_data_matrix_vehicle_state()
            state_boolean = np.astype(state,bool)
            max_num_passengers = int(np.max(nump))
            max_mode = max_num_passengers*2+2
            modes = np.empty(nump.shape,dtype=np.int_)
            modes_driving = nump*state + max_num_passengers+1 #modes for times when driving
            modes_idling = nump*np.logical_not(state_boolean) #modes for times when idling
            modes[state_boolean] = modes_driving[state_boolean] #selecting right modes with mask
            modes[np.logical_not(state_boolean)] = modes_idling[np.logical_not(state_boolean)]
            time_durations = np.diff(np.array(self._timepoints))
            max_mode = int(np.max(modes))
            num_vehicles = modes.shape[0]
            # assert that this makes sense
            assert num_vehicles == len(self._vehicle_id_index),\
                "Yeah, go over your code! Good thing it is a minefield of assertions."
            # assert np.all(modes[:,-1] == 0), \
            #     "Uuups, terminal state should be idling. Actually can allow this if doing live plot."
            # calculate
            result = np.zeros((num_vehicles,max_mode+1))
            for vehicle_id in range(0,num_vehicles):
                for mode in range(0,max_mode+1):
                    mask = modes[vehicle_id,0:-1]  == mode #ignore last element as it is the terminal state
                    if not np.any(mask): #if never in this mode, do not bother counting
                        continue
                    result[vehicle_id,mode] = np.sum(time_durations[mask])
            # assert result: time in all states needs to be the same, allow for some numerical instabilities
            sum_over_vehicles = np.sum(result,1)
            assert np.all(sum_over_vehicles <= sum_over_vehicles[0] + 1e-5) and \
                np.all(sum_over_vehicles >= sum_over_vehicles[0] - 1e-5), \
                f"Wait, vehicles have different total times in all modes: {sum_over_vehicles}. And you thought this code is so nice and nifty..."
            return result
        else:
            raise NotImplementedError(f"Did not implement getting data from the vehcile metrics with the identifier {identifier}")

    ### DISK OPERATIONS

    def flush_to_disk(self,
                      flush_all: bool = False):
        """
        Flush vehicle metrics to disk. Remove data in this object after.

        Works with h5py

        TODO add in vehicle ids
        TODO write corresponding load function

        Parameters
        ----------
        flush_all: bool
            Set to True to flush all values. Note that after the object cannot be used anymore
            (Why: add record can change records in situ and uses previous records)
        """
        if not VehicleMetrics.DO_FLUSH_TO_DISK:
            return
        
        filepath = f"out/{self._flushdir}/vehicle_metrics.h5"
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # handle flusshing all
        offset = 1 #amount of entries that should be left; only 0, 1 supportet
        if flush_all:
            offset = 0

        # do not do anything if there is no data
        if len(self._timepoints) <= offset and len(self._timepoints_waiting_passengers) <= offset:
            return
        
        # flush vehicle records
        if len(self._timepoints) > offset:
            vehicle_state_matrix = self._get_data_matrix_vehicle_state()
            vehicle_nump_matrix = self._get_data_matrix_vehicle_nump()
            vehicle_times = np.array(self._timepoints).reshape((-1,))
            num_vehciles = vehicle_state_matrix.shape[0]
            num_entries = vehicle_state_matrix.shape[1]
            assert num_entries == vehicle_nump_matrix.shape[1]
            assert num_entries == vehicle_times.shape[0]
            assert num_vehciles == vehicle_nump_matrix.shape[0]

            with h5py.File(filepath, "a") as f:
                group = f.require_group(self._HDF5_GROUP_VEHICLE)

                if self._DATASET_VEHICLE_STATE not in group: #first time
                    group.create_dataset(
                        self._DATASET_VEHICLE_STATE,
                        data=vehicle_state_matrix,
                        maxshape=(num_vehciles,None),
                    )
                    group.create_dataset(
                        self._DATASET_VEHICLE_NUMP,
                        data=vehicle_nump_matrix,
                        maxshape=(num_vehciles,None),
                    )
                    group.create_dataset(
                        self._DATASET_VEHICLE_TIME,
                        data=vehicle_times,
                        maxshape=(None,),
                    )

                    ## TODO add in vehicle IDs to load exactly the same way

                else: #append
                    vehicle_state_ds = group[self._DATASET_VEHICLE_STATE]
                    vehicle_nump_ds = group[self._DATASET_VEHICLE_NUMP]
                    vehicle_times_ds = group[self._DATASET_VEHICLE_TIME]

                    num_existing_entries = vehicle_state_ds.shape[1]
                    assert num_existing_entries == vehicle_nump_ds.shape[1]
                    assert num_existing_entries == vehicle_times_ds.shape[0]

                    vehicle_state_ds.resize((num_vehciles, num_existing_entries + num_entries-offset))
                    vehicle_nump_ds.resize((num_vehciles, num_existing_entries + num_entries-offset))
                    vehicle_times_ds.resize((num_existing_entries + num_entries-offset,))

                    vehicle_state_ds[:, num_existing_entries:] = \
                        vehicle_state_matrix[:,:num_entries-offset]
                    vehicle_nump_ds[:, num_existing_entries:] = \
                        vehicle_nump_matrix[:,:num_entries-offset]
                    vehicle_times_ds[num_existing_entries:] = \
                        vehicle_times[:num_entries-offset]
                    
                num_vr_flushed =  num_entries-offset
                self._total_vehicle_records_flushed += num_vr_flushed

                # clean up memory
                self._data_matrix_vehicle_state_cache: np.ndarray = None
                self._data_matrix_vehicle_nump_cache: np.ndarray = None

                last_timepoint = self._timepoints[-1]
                self._timepoints.clear()
                self._timepoints.append(last_timepoint)

                last_state_record = self._vehicle_state_records[-1]
                self._vehicle_state_records.clear()
                self._vehicle_state_records.append(last_state_record)

                last_nump_record = self._vehicle_nump_records[-1]
                self._vehicle_nump_records.clear()
                self._vehicle_nump_records.append(last_nump_record)
        else:
            num_vr_flushed = 0

        # flush waiting passengers records
        if len(self._timepoints_waiting_passengers) > offset:
            wpass_values = np.array(self._waiting_passengers).reshape((-1,))
            wpass_times = np.array(self._timepoints_waiting_passengers).reshape((-1,))
            num_entries = wpass_values.shape[0]
            assert num_entries == wpass_times.shape[0]

            with h5py.File(filepath, "a") as f:
                group = f.require_group(self._HDF5_GROUP_WAITINGPASS)

                if self._DATASET_WPASS_VALUES not in group: #first time
                    group.create_dataset(
                        self._DATASET_WPASS_VALUES,
                        data=wpass_values,
                        maxshape=(None,),
                    )
                    group.create_dataset(
                        self._DATASET_WPASS_TIMES,
                        data=wpass_times,
                        maxshape=(None,),
                    )
                else: #append
                    wpass_values_ds = group[self._DATASET_WPASS_VALUES]
                    wpass_times_ds = group[self._DATASET_WPASS_TIMES]

                    num_existing_entries = wpass_values_ds.shape[0]
                    assert num_existing_entries == wpass_times_ds.shape[0]

                    wpass_values_ds.resize((num_existing_entries + num_entries-offset,))
                    wpass_times_ds.resize((num_existing_entries + num_entries-offset,))

                    wpass_values_ds[num_existing_entries:] = \
                        wpass_values[:num_entries-offset]
                    wpass_times_ds[num_existing_entries:] = \
                        wpass_times[:num_entries-offset]
                    
                num_wp_flushed =  num_entries-offset
                self._total_waitpass_records_flushed += num_wp_flushed

                # clean up memory
                last_timepoint = self._timepoints_waiting_passengers[-1]
                self._timepoints_waiting_passengers.clear()
                self._timepoints_waiting_passengers.append(last_timepoint)

                last_record = self._waiting_passengers[-1]
                self._waiting_passengers.clear()
                self._waiting_passengers.append(last_record)
        else:
            num_wp_flushed = 0

        print(f"Flushed {num_vr_flushed} vehicle records and {num_wp_flushed} waiting "
              +f"passenger records to {filepath}. {'Can continue flushing' if not flush_all else 'This is was the last flush'}.",
              flush=True)
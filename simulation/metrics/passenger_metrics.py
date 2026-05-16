import uuid
import numpy as np
import h5py
from pathlib import Path
from enum import IntEnum, auto

from simulation.core.passenger import Passenger
from simulation.metrics.data_identifier import DataIdentifier
from simulation.utils.formathelper import FormatHelper
from simulation.utils.simtime import SimTime

class PassengerStatus(IntEnum):
    """
    Class to refer to the passenger status in the metrics = after everything; not tracking LIVE status
    """
    SERVED = 0
    """Passenger was served = started at A, arrived at B"""

    TIMEOUT = 1
    """Passenger timed out = was hanging out at A, was told to get lost by controller"""

class PassengerRecord:
    """
    Record of a single passenger

    Attributes
    ----------
    record: np.ndarray
        Records as a numpy array
        0 ... spawn time in s (from simulation start)
        1 ... pickup time in s (from simulation start)
        2 ... dropoff time in s (from simulation start)
        3 ... minimal journey time in s
        4 ... ride start time in s (from simulation start)
        5 ... x pickup coordinate
        6 ... y pickup coordinate
        7 ... x dropoff coordinate
        8 ... y dropoff coordinate

    ids: dict
        Dictionary storying the used IDs
        "passenger_id" ... UUID of passenger
        "pickup_location_id" ... UUID of pickup location
        "dropoff_location_id" ... UUID of dropoff location

    status: PassengerStatus
        Status of Passenger
    """

    NUM_ENTRIES = 8
    """amount of entries per record"""

    def __init__(self,
                 passenger: Passenger,
                 status: PassengerStatus,
                 minimal_journey_time_s: float = np.nan,
                 pickup_coords: tuple[float, float] = (np.nan, np.nan),
                 dropoff_coords: tuple[float, float] = (np.nan, np.nan),
    ):
        record = np.empty(PassengerRecord.NUM_ENTRIES,
                          dtype=np.float64)

        # write values over to records
        record[0] = passenger.time_spawn.time_s if passenger.time_spawn is not None else np.nan
        record[1] = passenger.time_pickup.time_s if passenger.time_pickup is not None else np.nan
        record[2] = passenger.time_dropoff.time_s if passenger.time_dropoff is not None else np.nan
        record[3] = minimal_journey_time_s
        record[4] = pickup_coords[0] # store X coord of pickup  
        record[5] = pickup_coords[1] # store Y coord of pickup
        record[6] = dropoff_coords[0] # store X coord of dropoff  
        record[7] = dropoff_coords[1] # store Y coord of dropoff
        self.record = record

        # add IDs
        self.ids = dict({
            "passenger_id": passenger.id,
            "pickup_location_id": passenger.location_pickup,
            "dropoff_location_id": passenger.location_dropoff,
        })

        # add status
        self.status = status


class PassengerMetrics:
    """
    Manage Metrics = Measures over Passengers

    Attributes
    ----------
    _passenger_records: list[PassengerRecord]
        list of passenger records
    _passenger_ids_with_records: set[uuid.UUID]
        set of which passengers are already in the records
    _data_matrix_cache: np.ndarray
        Data Matrix for quick access (built on demand)
        "wide, fat matrix" --> each record is a column (as numpy is row-major)

    _total_records_collected: int
        Total amount of records collected
    _total_records_flushed: int
        Total amount of records flushed
    _flushdir: str
        Name of directory used to flush to
    """

    DO_FLUSH_TO_DISK = True
    """whether data should be flushed to disk or not"""

    NUM_RECORDS_TILL_FLUSH = 1000
    """Number of passengers until flushed"""

    _HDF5_GROUP = "passenger_metrics"
    _DATASET_RECORDS = "records"
    _DATASET_PASSENGER_IDS = "passenger_ids"
    _DATASET_PICKUP_IDS = "pickup_ids"
    _DATASET_DROPOFF_IDS = "dropoff_ids"
    _DATASET_STATUS = "status"
    
    def __init__(self,
                 flushdir: str):
        self._passenger_records: list[PassengerRecord] = []
        self._passenger_ids_with_records: set[uuid.UUID] = set()
        self._data_matrix_cache: np.ndarray = None

        self._total_records_collected = 0
        self._total_records_flushed = 0
        self._flushdir = flushdir

    def __str__(self):
        # get data
        data_trip = self.get_passenger_data(DataIdentifier.PASSENGER_RECORDED_TRIP_DURATION)
        data_waiting = self.get_passenger_data(DataIdentifier.PASSENGER_RECORDED_WAITING_TIME)
        num_passengers = len(data_trip)
        mean_trip = np.nan if data_trip.size == 0 else np.mean(data_trip)
        max_trip = np.nan if data_trip.size == 0 else np.nanmax(data_trip, initial=np.nan)
        mean_waiting = np.nan if data_waiting.size == 0 else np.mean(data_waiting)
        max_waiting = np.nan if data_waiting.size == 0 else np.nanmax(data_waiting, initial=np.nan)
        # formulate string
        return f"Passenger Data:\n"+\
            f"\tNumber of Passengers: {num_passengers}\n"+\
            f"\tRide Time:\n"+\
            f"\t\tmean: {FormatHelper.format_duration_min_s(mean_trip) if not np.isnan(mean_trip) else "?"}\n"+\
            f"\t\tmax:  {FormatHelper.format_duration_min_s(max_trip) if not np.isnan(max_trip) else "?"}\n"+\
            f"\tWaiting Time:\n"+\
            f"\t\tmean: {FormatHelper.format_duration_min_s(mean_waiting) if not np.isnan(mean_waiting) else "?"}\n"+\
            f"\t\tmax:  {FormatHelper.format_duration_min_s(max_waiting) if not np.isnan(max_waiting) else "?"}\n"+\
            f"\tStorage on Disk:\n"+\
            f"\t\tcollected: {self._total_records_collected}\n"+\
            f"\t\tflushed:   {self._total_records_flushed}\n"
    def __repr__(self):
        return str(self)

    def add_records(self,
                    record: PassengerRecord):
        passenger_id = record.ids.get("passenger_id")
        assert isinstance(passenger_id, uuid.UUID)
        assert passenger_id not in self._passenger_ids_with_records, \
            f"Attempting to add records of passenger {passenger_id} to passenger records even though already present!"
        
        self._passenger_records.append(record)
        self._passenger_ids_with_records.add(passenger_id)
        self._total_records_collected += 1

        if PassengerMetrics.DO_FLUSH_TO_DISK and\
            len(self._passenger_ids_with_records) >= PassengerMetrics.NUM_RECORDS_TILL_FLUSH:
            self.flush_to_disk()

    def get_passenger_data(self,
                           identifier: DataIdentifier,
                           time_from: SimTime|None = None,
                           time_until: SimTime|None = None,
                           time_identifier: DataIdentifier|None = None,
                           return_data_only_from_served: bool = True,
        ) -> np.ndarray:
        """
        Return the measured journey duration

        Arguments
        ---------
        identifier: DataIdentifier
            What Data should be returned
        time_from: SimTime|None = None,
            (if given) only return data from this timepoint onwards; referring to the time_identifier for what time
        time_until: SimTime|None = None,
            (if given) only return data until this timepoint; referring to the time_identifier for what time
        time_identifier: DataIdentifier|None = None
            (if given) what time series data the time points refer to
        return_data_only_from_served: bool
            Whether to return the data only from the served passengers (default) or all (set to False)
        """
        return_value = None
        index: int = 0

        if identifier == DataIdentifier.PASSENGER_MINIMAL_TRIP_DURATION:
            index = 2
        elif identifier == DataIdentifier.PASSENGER_RECORDED_TRIP_DURATION:
            # compute directly from records
            data_matrix = self._get_data_matrix()
            return_value = data_matrix[2,:] - data_matrix[1,:]
        elif identifier == DataIdentifier.PASSENGER_RECORDED_WAITING_TIME:
            # compute directly from records
            data_matrix = self._get_data_matrix()
            return_value = data_matrix[1,:] - data_matrix[0,:]
        elif identifier == DataIdentifier.PASSENGER_TRIP_OPTIMALITY_NO_WAITING_TIME:
            # compute directly from records
            data_matrix = self._get_data_matrix()
            return_value = (data_matrix[2,:] - data_matrix[1,:]) / data_matrix[3,:]
        elif identifier == DataIdentifier.PASSENGER_TRIP_OPTIMALITY_WITH_WAITING_TIME:
            # compute directly from records
            data_matrix = self._get_data_matrix()
            return_value = (data_matrix[2,:] - data_matrix[0,:]) / data_matrix[3,:]
        elif identifier == DataIdentifier.PASSENGER_PICKUP_COORDINATES:
            index = [4,5]
        elif identifier == DataIdentifier.PASSENGER_DROPOFF_COORDINATES:
            index = [6,7]
        elif identifier == DataIdentifier.PASSENGER_PICKUP_LOCATION_IDS:
            return_value = self._get_list_ids("pickup")
        elif identifier == DataIdentifier.PASSENGER_DROPOFF_LOCATION_IDS:
            return_value = self._get_list_ids("dropoff")
        elif identifier == DataIdentifier.PASSENGER_RECORDED_REQUEST_SUBMITTING_TIME:
            index = 0
        elif identifier == DataIdentifier.PASSENGER_RECORDED_RIDE_START_TIME:
            index = 1
        elif identifier == DataIdentifier.PASSENGER_RECORDED_RIDE_END_TIME:
            index = 2
        elif identifier == DataIdentifier.PASSENGER_MASK_SERVED:
            return_value = self._get_status_mask(PassengerStatus.SERVED)
        elif identifier == DataIdentifier.PASSENGER_MASK_TIMEOUT:
            return_value = self._get_status_mask(PassengerStatus.TIMEOUT)
        else:
            raise NotImplementedError(f"Did not implement getting data from the passenger metrics with the identifier {identifier}")

        # get data from index (if the data is not present already)
        if return_value is None:
            data_matrix = self._get_data_matrix()
            return_value = data_matrix[index,:]

        # potentially filter data
        if return_data_only_from_served:
            mask = self._get_status_mask(PassengerStatus.SERVED)
            if isinstance(return_value, np.ndarray): #handle case where return-value is a list too (for UUIDs)
                return_value = return_value[mask]
            else:
                return_value = [x for x, keep in zip(return_value, mask) if keep]

        # handle time selections (if they are present)
        if time_identifier is None and (time_from is None or time_until is None):
            return return_value
        
        assert time_identifier is not None and (time_from is not None or time_until is not None), \
            "need at least one time from/to value to make sense... please pass this value"
        assert time_identifier in [DataIdentifier.PASSENGER_RECORDED_REQUEST_SUBMITTING_TIME,
                                   DataIdentifier.PASSENGER_RECORDED_RIDE_START_TIME,
                                   DataIdentifier.PASSENGER_RECORDED_RIDE_END_TIME], \
            "need a valid time identifier"
        if time_from is not None and time_until is not None:
            assert time_from <= time_until, "from needs to before until"
        times = self.get_passenger_data(identifier=time_identifier,
                                        return_data_only_from_served=return_data_only_from_served) #recursive magic
        mask = (times >= (time_from.time_s if time_from is not None else -np.inf)) \
                & (times <= (time_until.time_s if time_until is not None else np.inf))

        if isinstance(return_value, np.ndarray):
            return return_value[mask]
        else:
            return [x for x, keep in zip(return_value, mask) if keep]
    

    ### DISK OPERATIONS

    def flush_to_disk(self):
        """
        Flush passenger metrics to disk. Remove data present here after.

        Works with h5py
        """
        if not PassengerMetrics.DO_FLUSH_TO_DISK:
            return

        filepath = f"out/{self._flushdir}/passenger_metrics.h5"

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if len(self._passenger_records) == 0:
            return

        # Use cached data matrix
        data_matrix = self._get_data_matrix()
        new_records = self._passenger_records

        passenger_ids = np.array(
            [str(r.ids["passenger_id"]) for r in new_records],
            dtype="S36"
        )
        pickup_ids = np.array(
            [str(r.ids["pickup_location_id"]) for r in new_records],
            dtype="S36"
        )
        dropoff_ids = np.array(
            [str(r.ids["dropoff_location_id"]) for r in new_records],
            dtype="S36"
        )

        statuses = np.array(
            [int(r.status) for r in new_records],
            dtype=np.uint8
        )

        with h5py.File(filepath, "a") as f:

            group = f.require_group(self._HDF5_GROUP)

            # first write
            if self._DATASET_RECORDS not in group:

                group.create_dataset(
                    self._DATASET_RECORDS,
                    data=data_matrix,
                    maxshape=(PassengerRecord.NUM_ENTRIES, None),
                    dtype=np.float64,
                )

                group.create_dataset(
                    self._DATASET_PASSENGER_IDS,
                    data=passenger_ids,
                    maxshape=(None,),
                )

                group.create_dataset(
                    self._DATASET_PICKUP_IDS,
                    data=pickup_ids,
                    maxshape=(None,),
                )

                group.create_dataset(
                    self._DATASET_DROPOFF_IDS,
                    data=dropoff_ids,
                    maxshape=(None,),
                )

                group.create_dataset(
                    self._DATASET_STATUS,
                    data=statuses,
                    maxshape=(None,),
                    dtype=np.uint8
                )

            else: #append
                records_ds = group[self._DATASET_RECORDS]
                passenger_ds = group[self._DATASET_PASSENGER_IDS]
                pickup_ds = group[self._DATASET_PICKUP_IDS]
                dropoff_ds = group[self._DATASET_DROPOFF_IDS]
                status_ds = group[self._DATASET_STATUS]

                n_existing = records_ds.shape[1]
                n_new = data_matrix.shape[1]

                records_ds.resize((PassengerRecord.NUM_ENTRIES, n_existing + n_new))
                passenger_ds.resize((n_existing + n_new,))
                pickup_ds.resize((n_existing + n_new,))
                dropoff_ds.resize((n_existing + n_new,))
                status_ds.resize((n_existing + n_new,))

                records_ds[:, n_existing:] = data_matrix
                passenger_ds[n_existing:] = passenger_ids
                pickup_ds[n_existing:] = pickup_ids
                dropoff_ds[n_existing:] = dropoff_ids
                status_ds[n_existing:] = statuses

        num_flushed = data_matrix.shape[1]
        self._total_records_flushed += num_flushed
        print(f"Flushed {num_flushed} PassengerMetric records to {filepath}.", flush=True)
        # reset internal variables
        self._reset()

    @classmethod
    def load_from_disk(cls, filepath: str | Path) -> "PassengerMetrics":
        """
        Load PassengerMetrics from disk
        """

        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(filepath)

        metrics = cls(
            flushdir="metrics"
        )

        with h5py.File(filepath, "r") as f:

            if cls._HDF5_GROUP not in f:
                return metrics

            group = f[cls._HDF5_GROUP]

            records = group[cls._DATASET_RECORDS][:]
            passenger_ids = group[cls._DATASET_PASSENGER_IDS][:]
            pickup_ids = group[cls._DATASET_PICKUP_IDS][:]
            dropoff_ids = group[cls._DATASET_DROPOFF_IDS][:]
            status_values = group[cls._DATASET_STATUS][:]

            for i in range(records.shape[1]):

                record = PassengerRecord.__new__(PassengerRecord)
                record.record = records[:, i]
                record.ids = {
                    "passenger_id": uuid.UUID(passenger_ids[i].decode()),
                    "pickup_location_id": uuid.UUID(pickup_ids[i].decode()),
                    "dropoff_location_id": uuid.UUID(dropoff_ids[i].decode()),
                }
                record.status = PassengerStatus(status_values[i])

                metrics._passenger_records.append(record)
                metrics._passenger_ids_with_records.add(
                    record.ids["passenger_id"]
                )

            # stats
            metrics._total_records_collected = records.shape[1]
            metrics._total_records_flushed = 0

        return metrics
    
    ### PRIVATE ###

    def _get_data_matrix(self) -> np.ndarray:
        """Returns the data matrix by building it in case there are more records available"""
        if self._data_matrix_cache is not None \
            and self._data_matrix_cache.shape[1] == len(self._passenger_ids_with_records):
            return self._data_matrix_cache
        
        #rebuild cache
        res = np.empty((PassengerRecord.NUM_ENTRIES,len(self._passenger_ids_with_records)))
        for i, record in enumerate(self._passenger_records):
            res[:,i] = record.record
        self._data_matrix_cache = res

        return res 
    
    def _get_list_ids(self,
                      idtype: str) -> list[uuid.UUID]:
        """return only a list of ids determined by idtype"""
        if idtype == "passenger":
            key = "passenger_id"
        elif idtype == "pickup":
            key = "pickup_location_id"
        elif idtype == "dropoff":
            key = "dropoff_location_id"
        else:
            raise ValueError(f"Unkown key {idtype}.")
        
        res = []
        for record in self._passenger_records:
            res.append(record.ids[key]) #UUIDs are immutable, hence exposing them like this should not cause issues
        return res
    def _get_status_mask(self,
                         status: PassengerStatus,):
        return np.fromiter(
            (record.status == status for record in self._passenger_records),
            dtype=np.bool_,
            count=len(self._passenger_records)
        )

    def _reset(self):
        """
        Reset Memory
        """
        self._passenger_records.clear()
        self._passenger_ids_with_records.clear()
        self._data_matrix_cache: np.ndarray = None
import numpy as np
from pathlib import Path
import pickle as pkl
import h5py

from simulation.metrics.data_identifier import DataIdentifier

class CalculationTimeRecord:
    """
    Record of a single calculation time entry

    Note: opted for dictionary as could also add different values
    
    Attributes
    ----------
    record: np.ndarray
        array to store the records with the following indexes
            0 ... time in s that it took the controller to compute (real time)
            1 ... time in s where in simulation this computation was triggered
            2 ... time in s when this was computed (with 0 being start of simulation)
    """

    NUM_ENTRIES = 3
    """amount of entries per record"""

    def __init__(self,
                 computation_time: float,
                 simulation_timepoint: float,
                 real_timepoint: float) -> None:
        self.record: np.ndarray = np.array([
            computation_time,
            simulation_timepoint,
            real_timepoint],
            dtype=np.float64)
    def get_real_timepoint(self):
        return self.record[2]

class CalculationTimeMetrics:
    """
    Class to store and handle calucaltion times

    Attributes
    ----------
    _storage_controller_times: list[CalculationTimeRecord
        (private) storing the times it took for the controller to calculate
    _storage_env_times: list[CalculationTimeRecord]
        (private) storing the times it took for the environment to calculate
    _storage_matrix_controller_cache: np.ndarray
        (private) cache of matrix
    _storage_matrix_env_cache: np.ndarray
        (private) cache of matrix

    _total_records_collected_env: int
        Total amount of renvironments records collected
    _total_records_flushed_env: int
        Total amount of environment records flushed
    _flushdir: str
        Name of directory used to flush to
    """

    DO_FLUSH_TO_DISK = True
    """whether data should be flushed to disk or not"""

    NUM_RECORDS_TILL_FLUSH = 10_000
    """Number of environment calculation time until flushed"""

    _HDF5_GROUP = "calculationtime_metrics"
    _DATASET_RECORDS_CONTROLLER = "records_controller"
    _DATASET_RECORDS_ENV = "records_environment"

    def __init__(self,
                 flushdir: str):
        self._storage_controller_times: list[CalculationTimeRecord] = []
        self._storage_env_times: list[CalculationTimeRecord] = []
        self._storage_matrix_controller_cache: np.ndarray = None
        self._storage_matrix_env_cache: np.ndarray = None

        self._flushdir = flushdir
        self._total_records_flushed_env: int = 0
        self._total_records_collected_env: int = 0

    def __str__(self):
        # get data
        cputime_ctr = self.get_time_data(DataIdentifier.CALCULATION_CONTROLLER_TIMES)
        cputime_env = self.get_time_data(DataIdentifier.CALCULATION_ENVIRONMENT_TIMES)
        # formulate string
        return f"Computation Time Data:\n"+\
            f"Controller Computation Time:\n"+\
            f"\t\tmean: {f"{np.mean(cputime_ctr):.3f}" if len(cputime_ctr) != 0 else "?"}s\n"+\
            f"\t\tmax:  {f"{np.max(cputime_ctr):.3f}" if len(cputime_ctr) != 0 else "?" }s\n"+\
            f"Environment Computation Time:\n"+\
            f"\t\tmean: {f"{np.mean(cputime_env):.3f}" if len(cputime_env) != 0 else "?"}s\n"+\
            f"\t\tmax:  {f"{np.max(cputime_env):.3f}" if len(cputime_env) != 0 else "?" }s\n"+\
            f"\tStorage on Disk (only Environment Events):\n"+\
            f"\t\tcollected: {self._total_records_collected_env}\n"+\
            f"\t\tflushed:   {self._total_records_flushed_env}\n"
    def __repr__(self):
        return str(self)

    def add_controller_record(self,
                              record = CalculationTimeRecord):
        # ensure that monotone
        assert len(self._storage_controller_times) == 0 \
            or self._storage_controller_times[-1].get_real_timepoint() <= record.get_real_timepoint(), \
            "Stop violating the 2nd law of thermodynamics!"
        # add
        self._storage_controller_times.append(record)
    def add_env_record(self,
                       record = CalculationTimeRecord):
        # ensure that monotone
        assert len(self._storage_env_times) == 0 \
            or self._storage_env_times[-1].get_real_timepoint() <= record.get_real_timepoint(), \
            "Stop violating the 2nd law of thermodynamics!"
        # add
        self._storage_env_times.append(record)
        self._total_records_collected_env += 1

        if CalculationTimeMetrics.DO_FLUSH_TO_DISK and\
            len(self._storage_env_times) >= CalculationTimeMetrics.NUM_RECORDS_TILL_FLUSH:
            self.flush_to_disk()

    def get_time_data(self,
                      identifier: DataIdentifier) -> np.ndarray | tuple[np.ndarray, ...]:
        """
        Obtain the data from the calcualtion time metric according to the indentifier

        Returns the values in tuples (if needed)
        """
        if identifier == DataIdentifier.CALCULATION_CONTROLLER_TIME_AT_SIM_TIME:
            data = self._get_matrix_controller()
            return (data[1,:],data[0,:])
        elif identifier == DataIdentifier.CALCULATION_CONTROLLER_TIME_AT_REAL_TIME:
            data = self._get_matrix_controller()
            return (data[2,:],data[0,:])
        elif identifier == DataIdentifier.CALCULATION_CONTROLLER_REALTIME_VS_SIMTIME:
            data = self._get_matrix_controller()
            return (data[2,:],data[1,:])
        elif identifier == DataIdentifier.CALCULATION_CONTROLLER_TIMES:
            data = self._get_matrix_controller()
            return data[0,:]
        elif identifier == DataIdentifier.CALCULATION_ENVIRONMENT_TIME_AT_SIM_TIME:
            data = self._get_matrix_env()
            return (data[1,:],data[0,:])
        elif identifier == DataIdentifier.CALCULATION_ENVIRONMENT_TIME_AT_REAL_TIME:
            data = self._get_matrix_env()
            return (data[2,:],data[0,:])
        elif identifier == DataIdentifier.CALCULATION_ENVIRONMENT_REALTIME_VS_SIMTIME:
            data = self._get_matrix_env()
            return (data[2,:],data[1,:])
        elif identifier == DataIdentifier.CALCULATION_ENVIRONMENT_TIMES:
            data = self._get_matrix_env()
            return data[0,:]
        else:
            raise NotImplementedError(f"This is not the function you are looking for. This function cannot serve you the data {identifier}.")

    ### PRIVATE

    def _get_matrix_controller(self) -> np.ndarray:
        if self._storage_matrix_controller_cache is None \
            or self._storage_matrix_controller_cache.shape[1] != len(self._storage_controller_times):
            #rebuild
            matrix = np.empty((3,len(self._storage_controller_times)),
                              dtype=np.float64)
            for i,record in enumerate(self._storage_controller_times):
                matrix[:,i] = record.record
            self._storage_matrix_controller_cache = matrix
        return self._storage_matrix_controller_cache
    def _get_matrix_env(self) -> np.ndarray:
            if self._storage_matrix_env_cache is None \
                or self._storage_matrix_env_cache.shape[1] != len(self._storage_env_times):
                #rebuild
                matrix = np.empty((3,len(self._storage_env_times)),
                                dtype=np.float64)
                for i,record in enumerate(self._storage_env_times):
                    matrix[:,i] = record.record
                self._storage_matrix_env_cache = matrix
            return self._storage_matrix_env_cache
    
    ### DISK OPERATIONS
    def flush_to_disk(self):
        """
        Flush passenger metrics to disk. Remove data present here after.

        Works with h5py
        """
        if not CalculationTimeMetrics.DO_FLUSH_TO_DISK:
            return

        filepath = f"out/{self._flushdir}/calculation_metrics.h5"

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if len(self._storage_controller_times) == 0 \
            and len(self._storage_env_times) == 0:
            return

        # Use cached data matrix
        data_matrix_controller = self._get_matrix_controller()
        data_matrix_env = self._get_matrix_env()

        with h5py.File(filepath, "a") as f:

            group = f.require_group(self._HDF5_GROUP)

            # first write
            if self._DATASET_RECORDS_ENV not in group:

                group.create_dataset(
                    self._DATASET_RECORDS_CONTROLLER,
                    data=data_matrix_controller,
                    maxshape=(CalculationTimeRecord.NUM_ENTRIES, None),
                    dtype=np.float64,
                )
                group.create_dataset(
                    self._DATASET_RECORDS_ENV,
                    data=data_matrix_env,
                    maxshape=(CalculationTimeRecord.NUM_ENTRIES, None),
                    dtype=np.float64,
                )

            else: #append
                records_controller_ds = group[self._DATASET_RECORDS_CONTROLLER]
                records_env_ds = group[self._DATASET_RECORDS_ENV]

                n_existing_controller = records_controller_ds.shape[1]
                n_new_controller = data_matrix_controller.shape[1]
                n_existing_env = records_env_ds.shape[1]
                n_new_env = data_matrix_env.shape[1]

                if n_new_env != 0:
                    records_env_ds.resize((CalculationTimeRecord.NUM_ENTRIES,
                                           n_existing_env + n_new_env))
                    records_env_ds[:, n_existing_env:] = data_matrix_env

                if n_new_controller != 0:
                    records_controller_ds.resize((CalculationTimeRecord.NUM_ENTRIES,
                                                  n_existing_controller + n_new_controller))
                    records_controller_ds[:, n_existing_controller:] = data_matrix_controller

        num_flushed_env = data_matrix_env.shape[1]
        num_flushed_controller = data_matrix_controller.shape[1]
        self._total_records_flushed_env += num_flushed_env
        print(f"Flushed {num_flushed_env} (environemnt), {num_flushed_controller} (controller) CalculationTimeMetrics records to {filepath}.", flush=True)
        # reset internal variables
        self._reset()

    @classmethod
    def load_from_disk(cls, filepath: str | Path) -> "CalculationTimeMetrics":
        """
        Load CalculationTimeMetrics from disk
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

            records_env = group[cls._DATASET_RECORDS_ENV][:]
            records_controller = group[cls._DATASET_RECORDS_CONTROLLER][:]

            for i in range(records_env.shape[1]):
                record = CalculationTimeRecord.__new__(CalculationTimeRecord)
                record.record = records_env[:, i]

                metrics._storage_env_times.append(record)
            for i in range(records_controller.shape[1]):
                record = CalculationTimeRecord.__new__(CalculationTimeRecord)
                record.record = records_controller[:, i]

                metrics._storage_controller_times.append(record)

            # stats
            metrics._total_records_collected_env = records_env.shape[1]
            metrics._total_records_flushed_env = 0

        return metrics

    def _reset(self):
        """
        Reset Memory
        """
        self._storage_controller_times.clear()
        self._storage_env_times.clear()
        self._storage_matrix_controller_cache: np.ndarray = None
        self._storage_matrix_env_cache: np.ndarray = None
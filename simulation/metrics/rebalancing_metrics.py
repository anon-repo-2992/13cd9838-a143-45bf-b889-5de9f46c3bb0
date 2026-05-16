"""Metrics for Rebalancing Controllers"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from datetime import datetime
import os
from pathlib import Path
import h5py
import pickle

from simulation.geo import RegionDivision
from simulation.metrics.metric_plot import MetricPlot
from simulation.utils.simtime import SimTime

class RebalancingRecord:
    """Record of a single rebalancing action"""

    def __init__(self,
            timestamp_s: float,
            spots: np.ndarray,
            empty_vehicles: np.ndarray,
            target_dist: np.ndarray|None,
    ):
        self.timestamp_s = timestamp_s
        self.spots = spots
        self.empty_vehicles = empty_vehicles
        self.target_dist = target_dist

class RebalancingMetrics:
    """Metrics handling rebalancing data
    
    Compared to other metrics, can plot itself"""

    DEBUG_PRINT = False
    """enable, disable debug prints"""

    NUM_RECORDS_TILL_FLUSH = 100
    """amount of records until flushing"""

    _HDF5_GROUP = "rebalancing_metrics"
    _DATASET_TIMESTAMPS = "timestamps"
    _DATASET_SPOTS = "spots"
    _DATASET_VEHICLES = "empty_vehicles"
    _DATASET_TARGETDIST = "target_distribution"

    _INT_VALUE_NO_ENTRY = -1 #value that corresponds to no entry

    def __init__(self,
            region_division: RegionDivision,            
    ):
        self._storage_records: list[RebalancingRecord] = []
        self._region_division: RegionDivision = region_division

        # determine if on **** or not and set flushdirectory
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if "SLURM_JOB_ID" in os.environ:
            RebalancingMetrics._debug_print("Running on **** (SLURM job id in evnironmentdetected)")
            task_id = str(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
            job_id = str(os.environ.get("SLURM_JOB_ID", 0))
            flushname = "metrics_rebalancing__"+job_id+"_"+task_id+"__"+timestamp
        else:
            flushname = "metrics_rebalancing__" + timestamp
        self._flushdir = flushname #what directory to flush to
        self._total_records_flushed = 0
        self._total_records_collected = 0

    def add_record(self,
            timestamp: SimTime,
            spots: np.ndarray,
            empty_vehicles: np.ndarray,
            target_distribution: np.ndarray|None = None,
    ):
        """Add record; does copy all values"""
        self._storage_records.append(RebalancingRecord(
            timestamp_s=timestamp.time_s,
            spots=spots.copy(),
            empty_vehicles=empty_vehicles.copy(),
            target_dist=target_distribution.copy() if target_distribution is not None else None,
        ))

        if len(self._storage_records) >= RebalancingMetrics.NUM_RECORDS_TILL_FLUSH:
            self.flush_to_disk()

    def _get_timestamps_storage(self):
        """from the records, build a timestamp numpy array"""
        return np.fromiter(
            (record.timestamp_s for record in self._storage_records),
            dtype=np.float64,
            count=len(self._storage_records)
        )
    def _get_spots_storage(self):
        """gets a data matrix of all spots from storage
        
        dim 0: region; dim 1: time index"""
        data_spots = np.zeros((self._region_division.num_regions(),len(self._storage_records)),
                              dtype=np.int_)
        for i, record in enumerate(self._storage_records):
            data_spots[:,i] = record.spots
        return data_spots
    def _get_vehicles_storage(self):
        """gets a data matrix of all empty vehicles from storage
        
        dim 0: region; dim 1: time index"""
        data_vehicles = np.zeros((self._region_division.num_regions(),len(self._storage_records)),
                              dtype=np.int_)
        for i, record in enumerate(self._storage_records):
            data_vehicles[:,i] = record.empty_vehicles
        return data_vehicles
    def _get_targetdist_storage(self):
        """gets a data matrix of all target distributions from storage
        
        dim 0: region; dim 1: time index"""
        data_dist = np.zeros((self._region_division.num_regions(),len(self._storage_records)),
                              dtype=np.int_)
        for i, record in enumerate(self._storage_records):
            data_dist[:,i] = record.target_dist if record.target_dist is not None else self._INT_VALUE_NO_ENTRY
        return data_dist
    
    ### DISK OPERATIONS ###

    def flush_to_disk(self):
        """
        Flush Data (so far) to disk. Remove data stored here after
        """
        filepath = f"out/{self._flushdir}/rebalancing_metrics.h5"

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        if len(self._storage_records) == 0:
            return

        # Use cached data matrix
        data_timestamps = self._get_timestamps_storage()
        data_spots = self._get_spots_storage()
        data_vehicles = self._get_vehicles_storage()
        data_dist = self._get_targetdist_storage()

        first_flush = False
        with h5py.File(filepath, "a") as f:

            group = f.require_group(self._HDF5_GROUP)

            # first write
            if self._DATASET_TIMESTAMPS not in group:
                group.create_dataset(
                    self._DATASET_TIMESTAMPS,
                    data=data_timestamps,
                    maxshape=(None,),
                    dtype=np.float64,
                )
                group.create_dataset(
                    self._DATASET_SPOTS,
                    data=data_spots,
                    maxshape=(data_spots.shape[0],None),
                )
                group.create_dataset(
                    self._DATASET_VEHICLES,
                    data=data_vehicles,
                    maxshape=(data_vehicles.shape[0],None),
                )
                group.create_dataset(
                    self._DATASET_TARGETDIST,
                    data=data_dist,
                    maxshape=(data_dist.shape[0],None),
                )     
                first_flush = True            

            else: #append
                timestamps_ds = group[self._DATASET_TIMESTAMPS]
                spots_ds = group[self._DATASET_SPOTS]
                vehicles_ds = group[self._DATASET_VEHICLES]
                dist_ds = group[self._DATASET_TARGETDIST]

                n_existing = spots_ds.shape[1]
                n_new = data_spots.shape[1]

                timestamps_ds.resize((n_existing + n_new,))
                spots_ds.resize((spots_ds.shape[0],n_existing + n_new))
                vehicles_ds.resize((vehicles_ds.shape[0],n_existing + n_new))
                dist_ds.resize((dist_ds.shape[0],n_existing+n_new))

                timestamps_ds[n_existing:] = data_timestamps
                spots_ds[:, n_existing:] = data_spots
                vehicles_ds[:, n_existing:] = data_vehicles
                dist_ds[:, n_existing:] = data_dist

        num_flushed = data_spots.shape[1]
        self._total_records_flushed += num_flushed
        print(f"Flushed {num_flushed} RebalancingMetric records to {filepath}.", flush=True)
        # reset internal variables
        self._reset()

        # pickle region division too if first flush
        if first_flush:
            with open(f"out/{self._flushdir}/region_division.pkl", "wb") as f:
                pickle.dump(self._region_division,f)
            print("Additionally stored the used region division there.", flush=True)

    @classmethod
    def load_from_disk(cls, filepath: str | Path) -> "RebalancingMetrics":
        """
        Load PassengerMetrics from disk
        """

        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(filepath)

        metrics = cls(
            region_division=None
        )
        metrics._flushdir = "out/metrics_loaded"

        with h5py.File(filepath, "r") as f:

            if cls._HDF5_GROUP not in f:
                return metrics

            group = f[cls._HDF5_GROUP]

            timestamps = group[cls._DATASET_TIMESTAMPS][:]
            spots = group[cls._DATASET_SPOTS][:]
            vehicles = group[cls._DATASET_VEHICLES][:]
            dist = group[cls._DATASET_TARGETDIST][:]

            for i in range(spots.shape[1]):

                record = RebalancingRecord.__new__(RebalancingRecord)
                record.timestamp_s = timestamps[i]
                record.spots = spots[:, i]
                record.empty_vehicles = vehicles[:,i]
                record.target_dist = dist[:,i] if not dist[0,i] == cls._INT_VALUE_NO_ENTRY else None

                metrics._storage_records.append(record)

            # stats
            metrics._total_records_collected = spots.shape[1]
            metrics._total_records_flushed = 0

        # also load region division
        with open(filepath.with_name("region_division.pkl"), "rb") as f:
            metrics._region_division = pickle.load(f)

        return metrics

    def _reset(self):
        self._storage_records.clear()

    ### PLOT FUNCTIONS ###

    def plot(self,
             show_plot = False,
             store_plot = False):
        """plot a figure for the storage"""
        # set up figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        fig.canvas.manager.set_window_title("Rebalancing Controller")

        # get data
        timestamps = self._get_timestamps_storage()
        data_timestamps = np.array(timestamps)
        data_spots = self._get_spots_storage()

        # compute what wanna plot
        l1_errors_spots = np.abs(data_spots - np.mean(data_spots,axis=0))

        # plot
        self._plot_2d_data_spread(
            ax=ax, timestamps=data_timestamps, data=l1_errors_spots,
            color='blue', desc=f"L1 Error"
        )

        # cosmetics
        MetricPlot._set_axis_for_simtime(ax,which='x')
        ax.set_ylabel('L1 Error')
        ax.set_title("Evolution of Free Spot Spread over Regions")
        ax.legend()
        ax.grid(True)

        fig.tight_layout() #fix overlaps

        # show and store
        if store_plot:
            filepath_str = f"out/{self._flushdir}/spread_evolution.png"
            filepath = Path(filepath_str)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(filepath_str, dpi=300)
            print(f"Stored rebalancing spread plot as png at out/{self._flushdir}/.", flush=True)

        if show_plot:
            plt.show(block=False)
            plt.pause(0.01)

        return fig

    def _plot_2d_data_spread(self,
                             ax: Axes, timestamps, data, color: str,desc: str):
        # prepare data
        min_err = np.min(data, axis=0)         # shape: (n_timepoints,)
        max_err = np.max(data, axis=0)         # shape: (n_timepoints,)
        qlow = np.quantile(data, 0.05, axis=0)  # shape: (n_timepoints,)
        qhigh = np.quantile(data, 0.95, axis=0)
        mean = np.mean(data,axis=0)

        # plot
        ax.fill_between(timestamps, qlow, qhigh, alpha=0.1, label='5-95% Quantile', color=color)
        ax.plot(timestamps, mean, label=f"Mean {desc}", color=color)
        ax.plot(timestamps, min_err, linestyle=':', color=color, alpha=0.6, label='Min/Max')
        ax.plot(timestamps, max_err, linestyle=':', color=color, alpha=0.6)


    ### DEBUG
    def _debug_print(txt: str):
        if RebalancingMetrics.DEBUG_PRINT:
            print(txt, flush=True)

    
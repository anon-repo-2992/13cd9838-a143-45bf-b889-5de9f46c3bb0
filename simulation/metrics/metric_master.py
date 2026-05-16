import uuid
import matplotlib.pyplot as plt
import pickle as pkl
import time
from datetime import datetime
import os

from simulation.core.passenger import Passenger
from simulation.core.vehicle import Vehicle
from simulation.core.vehicle_state import VehicleState
from simulation.geo import Geography
from simulation.metrics.calculation_metrics import CalculationTimeMetrics, CalculationTimeRecord
from simulation.metrics.data_identifier import DataIdentifier
from simulation.metrics.metric_plot import MetricPlot
from simulation.metrics.passenger_metrics import PassengerMetrics, PassengerRecord, PassengerStatus
from simulation.metrics.vehicle_metrics import VehicleMetrics
from simulation.utils.formathelper import FormatHelper
from simulation.utils.simtime import SimTime

class MetricMaster:
    """
    Managing all the metrics. 
    Use to record data or visualize data.

    Attributes
    ----------
    passenger_metrics: PassengerMetrics
        Metrics of passengers
    vehicle_metrics: VehicleMetrics
        Metrics of vehicles
    calcualtion_metrics: CalculationTimeMetrics
        Netrics of calculation times

    _geo: Geography
        (private) Geograpy object to do some trajectory calcualtions
    _metric_plot: MetricPlot
        (private) Plot object to do the plots with
    """

    DEBUG_PRINT = False
    """Enable Debug Prints"""

    COLLECT_VEHICLE_METRICS = False
    """Whether or not the vehicle metrics are collected"""

    COLLECT_PASSENGER_METRICS = True
    """Whether or not the passenger metrics are collected"""

    COLLECT_COMPUTATION_METRICS = True
    """Whether or not the compuation metrics are collected"""


    def __init__(self,
                 vehicle_ids: set[uuid.UUID],
                 geo: Geography):
        self._geo = geo

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        
        # determine if on server or not
        if "SLURM_JOB_ID" in os.environ:
            MetricMaster._debug_print("Running on Server (SLURM job id in evnironmentdetected)")
            task_id = str(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
            job_id = str(os.environ.get("SLURM_JOB_ID", 0))
            flushname = "metrics__"+job_id+"_"+task_id+"__"+timestamp
        else:
            flushname = "metrics__" + timestamp
        
        self.passenger_metrics: PassengerMetrics = PassengerMetrics(
            flushdir=flushname
        )
        self.vehicle_metrics: VehicleMetrics = VehicleMetrics(
            vehicle_ids=vehicle_ids,
            flushdir=flushname
        )
        self.calcualtion_metrics: CalculationTimeMetrics = CalculationTimeMetrics(
            flushdir=flushname,
        )

        self._metric_plot: MetricPlot = MetricPlot(
            passenger_metrics=self.passenger_metrics,
            vehicle_metrics=self.vehicle_metrics,
            calculation_metrics=self.calcualtion_metrics
        )

    def __str__(self):
        #get data
        time,_ = self.vehicle_metrics.get_vehicle_time_data(
            DataIdentifier.VEHICLE_NUM_PASSENGER_RIDING_AT_TIME_TOTAL)
        simulation_duration = time[-1]-time[0]
        #construct string
        return f"General Data:\n"+\
            f"\tSimulated Duration: {FormatHelper.format_time_duration(simulation_duration)}\n"+\
            f"{self.passenger_metrics}{self.vehicle_metrics}{self.calcualtion_metrics}"
    def __repr__(self):
        return str(self)
  
    def extract_passenger(self,
                          passenger: Passenger,
                          status_at_extraction: PassengerStatus = PassengerStatus.SERVED,
        ):
        """
        Extract all information of a passenger object and stores them locally

        Note: only makes sense if this passenger is removed after and not extracted again
        """
        if not MetricMaster.COLLECT_PASSENGER_METRICS:
            return
        MetricMaster._debug_print(
            f"Extracting information of passenger {passenger.id}..."
        )
    # caluclate minimal time
        min_time = self._geo.predict_travel_duration(
            departure_location=passenger.location_pickup,
            arrival_location=passenger.location_dropoff
        )
        # Get pickup and dropoff coordinates
        pickup_coordinates = tuple(
            self._geo.get_location_coordinates(passenger.location_pickup))
        droppoff_coordinates = tuple(
            self._geo.get_location_coordinates(passenger.location_dropoff))

        # add record
        self.passenger_metrics.add_records(
            record=PassengerRecord(
                passenger=passenger,
                status=status_at_extraction,
                minimal_journey_time_s=min_time.duration_s,
                pickup_coords=pickup_coordinates,
                dropoff_coords=droppoff_coordinates,
            )
        )

    def callback_vehicle_stateupdate(self,
                                     time: SimTime,
                                     vehicle: Vehicle,
                                     old_state: VehicleState):
        """callback function that needs to be called from the 
        env loop whenever there is a state change"""
        if not MetricMaster.COLLECT_VEHICLE_METRICS:
            return
        self.vehicle_metrics.add_record(
            time_s = time.time_s,
            state_old=old_state,
            state_new=vehicle.state,
            num_p_new=len(vehicle.passengers),
            num_p_old=len(vehicle.passengers),
            vehicle_id=vehicle.id
        )

    def callback_vehicle_passengerchange(self,
                                         time: SimTime,
                                         vehicle: Vehicle,
                                         old_num_passenger: int):
        """callback function that needs to be called from the 
        env loop whenever the passengers in a vehicle change"""
        if not MetricMaster.COLLECT_VEHICLE_METRICS:
            return
        self.vehicle_metrics.add_record(
            time_s = time.time_s,
            state_old=vehicle.state,
            state_new=vehicle.state,
            num_p_new=len(vehicle.passengers),
            num_p_old=old_num_passenger,
            vehicle_id=vehicle.id
        )

    def callback_waiting_passengerchange(self,
                                         time: SimTime,
                                         old_at_location: int,
                                         new_at_location: int):
        """callback function that needs to be called from the 
        env loop whenver the amount of waiting passengers at a location changes"""
        if not MetricMaster.COLLECT_VEHICLE_METRICS:
            return
        self.vehicle_metrics.add_record_waiting(
            time_s=time.time_s,
            delta=new_at_location-old_at_location
        )

    def register_controller_computation(self,
                                        computation_time_s: float,
                                        simulation_timepoint: SimTime,
                                        realtime_timepoint_s: float):
        """
        Register how long a computation of the controller took

        Parameters
        ----------
        computation_time_s: float
            computation time of the controller in s (real time)
        simulation_timepoint: SimTime
            timepoint when the computation _started_ in the simulation
        realtime_timepoint_s: float
            timepoint when the computation _started_ in real time (with 0 being the start of the simulation)
        """
        if not MetricMaster.COLLECT_COMPUTATION_METRICS:
            return
        self.calcualtion_metrics.add_controller_record(
            CalculationTimeRecord(
                computation_time=computation_time_s,
                simulation_timepoint=simulation_timepoint.time_s,
                real_timepoint=realtime_timepoint_s
            )
        )
    
    def register_env_computation(self,
                                        computation_time_s: float,
                                        simulation_timepoint: SimTime,
                                        realtime_timepoint_s: float):
        """
        Register how long a computation of the environment took

        Parameters
        ----------
        computation_time_s: float
            computation time of the environment in s (real time)
        simulation_timepoint: SimTime
            timepoint when the computation _started_ in the simulation
        realtime_timepoint_s: float
            timepoint when the computation _started_ in real time (with 0 being the start of the simulation)
        """
        if not MetricMaster.COLLECT_COMPUTATION_METRICS:
            return
        self.calcualtion_metrics.add_env_record(
            CalculationTimeRecord(
                computation_time=computation_time_s,
                simulation_timepoint=simulation_timepoint.time_s,
                real_timepoint=realtime_timepoint_s
            )
        )
        
    def plot(self):
        """
        Create all plots
        """
        MetricMaster._debug_print("Plotting collected Environment Metrics...")
        if self.COLLECT_PASSENGER_METRICS:
            self._metric_plot.plot_passenger_metrics()
        if self.COLLECT_VEHICLE_METRICS:
            self._metric_plot.plot_vehicle_metrics()
        if self.COLLECT_COMPUTATION_METRICS:
            self._metric_plot.plot_calculation_metrics(show_plot=True)

        #save
        self._metric_plot.save_figure()

        #show
        plt.show(block=False)
        #input("Showing Plot of Environment Metrics. Press ENTER to continue.")

    def flush_to_disk(self,
                      final: bool = False):
        """
        Trigger a flush of all underlying metrics
        
        Parameters
        ----------
        final: bool
            set to True if the flash should be final, i.e. that afterwards no data can be collected anymore
        """
        MetricMaster._debug_print("Flushing all stored metrics to disk...")
        if MetricMaster.COLLECT_PASSENGER_METRICS:
            self.passenger_metrics.flush_to_disk()
        if MetricMaster.COLLECT_VEHICLE_METRICS:
            self.vehicle_metrics.flush_to_disk(flush_all=final)
        if MetricMaster.COLLECT_COMPUTATION_METRICS:
            self.calcualtion_metrics.flush_to_disk()
    
    ### DEBUG ###
    def _debug_print(str: str):
        if MetricMaster.DEBUG_PRINT:
            print("[METRIC] "+str, flush=True)
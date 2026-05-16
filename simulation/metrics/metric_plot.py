
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
import seaborn as sns
# import scienceplots
from datetime import datetime

from simulation.metrics.calculation_metrics import CalculationTimeMetrics
from simulation.metrics.data_identifier import DataIdentifier
from simulation.metrics.passenger_metrics import PassengerMetrics
from simulation.metrics.vehicle_metrics import VehicleMetrics
from simulation.utils.formathelper import FormatHelper


class MetricPlot:
    """
    Handles plots for metrics

    Attributes
    ----------
    _passenger_metrics: PassengerMetrics
        (private) reference to the passengermetrics (access via MetricMaster!)
    _vehicle_metrics: VehicleMetrics
        (private) reference to teh vehicle metrics (access via MetricMaster!)
    _calcualtion_metrics: CalculationTimeMetrics
        (private) reference to the calculation time metrics (access via MetricMaster!)
    _fig_storage: dict[str,Figure]
        (private) storage of figures (to save them after)
    """

    def __init__(self,
                 passenger_metrics: PassengerMetrics,
                 vehicle_metrics: VehicleMetrics,
                 calculation_metrics: CalculationTimeMetrics):
        # set up data references
        self._passenger_metrics: PassengerMetrics = passenger_metrics
        self._vehicle_metrics: VehicleMetrics = vehicle_metrics
        self._calcualtion_metrics: CalculationTimeMetrics = calculation_metrics
        # plt.style.use(['science','ieee'])
        self._fig_storage: dict[str,Figure] = dict()

    def plot_passenger_metrics(self,
                               show_plot = False):
        """
        creates and plots a figure with passenger results
        """
        # plt.style.use(['science','ieee'])
        data = self._passenger_metrics.get_passenger_data(
            DataIdentifier.PASSENGER_RECORDED_WAITING_TIME)
        numPassangers = len(data)
        # create figure
        fig, axes = plt.subplots(2, 2, figsize=(8, 8))
        fig.canvas.manager.set_window_title(f"Environment Passenger Metrics (Passangers Served: {numPassangers})")
        fig.suptitle(f"Environment Passenger Metrics (Passangers Served: {numPassangers})", fontsize=16)
        self._fig_storage['passenger_metrics'] = fig
        # ax_ridetime: Axes = axes[0]
        # ax_waitingtime: Axes = axes[1]
        ax_ridetime: Axes = axes[0, 0]
        ax_waitingtime: Axes = axes[0, 1]
        ax_optimalitynowaittime: Axes = axes[1, 0]
        ax_optimalitywaittime: Axes = axes[1, 1]

        # plot different axis
        ax = ax_ridetime
        data = self._passenger_metrics.get_passenger_data(
            DataIdentifier.PASSENGER_RECORDED_TRIP_DURATION)
        
        ax.set_title("Passenger Ride Time")
        ax.set_xlabel("Ride Time in Minutes")
        ax.set_ylabel("Number of Trips")
        ax.grid(True)
        ax.xaxis.set_major_formatter(FuncFormatter(FormatHelper.format_duration_min))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_locator(MultipleLocator(60*10)) #grid every 10min
        #plot data
        sns.histplot(data=data,ax=ax,
                     stat='count',
                     kde=True)
        # sns.kdeplot(data=data,ax=ax)
        # sns.rugplot(data=data,ax=ax)
        #add mean
        
        mean_data = np.mean(data)
        ax.axvline(
            mean_data,
            color='red', linestyle='--', linewidth=1,
            label=f'Mean = {FormatHelper.format_duration_min_s(mean_data)}'
        )
        ax.legend()
        plt.rcParams['patch.linewidth'] = 0
        plt.rcParams['patch.edgecolor'] = 'none'
        ax = ax_waitingtime
        data = self._passenger_metrics.get_passenger_data(
            DataIdentifier.PASSENGER_RECORDED_WAITING_TIME)
        ax.set_title("Passenger Waiting Time")
        ax.set_xlabel("Waiting Time in Minutes")
        ax.set_ylabel("Number of Trips")
        ax.grid(True)
        ax.xaxis.set_major_formatter(FuncFormatter(FormatHelper.format_duration_min))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_locator(MultipleLocator(60*5)) #grid every 5 minutes
        #plot data
        sns.histplot(data=data,ax=ax,
                     stat='count',
                     kde=True)
        # sns.rugplot(data=data,ax=ax)
        #add mean
        mean_data = np.mean(data)
        ax.axvline(
            mean_data,
            color='red', linestyle='--', linewidth=1,
            label=f'Mean = {FormatHelper.format_duration_min_s(mean_data)}'
        )
        ax.legend()

        ax = ax_optimalitynowaittime
        data = self._passenger_metrics.get_passenger_data(
            DataIdentifier.PASSENGER_TRIP_OPTIMALITY_NO_WAITING_TIME)
        ax.set_title("Trip Optimality without Waiting Time")
        ax.set_xlabel(r"Optimality $\frac{T}{\min T}$")
        ax.set_ylabel("Density")
        ax.grid(True)
        #plot data
        if not (np.all(data <= 1.0+1e-5) and np.all(data >= 1.0-1e-5)):
            sns.histplot(data=data,ax=ax,
                         stat='density',
                         kde=True)
            sns.rugplot(data=data,ax=ax)
        else:
            ax.plot([1, 1], [1, 0], color=sns.color_palette()[0])
            ax.plot([1, 3], [0, 0], color=sns.color_palette()[0])
            ax.text(2, 0.05, "All Optimal", ha='center', va='bottom', fontsize=12)
            sns.rugplot(data=data,ax=ax)
        #add mean
        mean_data = np.mean(data)
        ax.axvline(
            mean_data,
            color='red', linestyle='--', linewidth=1,
            label=f'Mean = {mean_data:.2f}'
        )
        ax.legend()
        ax.set_ylim(0,1)

        ax = ax_optimalitywaittime
        data = self._passenger_metrics.get_passenger_data(
            DataIdentifier.PASSENGER_TRIP_OPTIMALITY_WITH_WAITING_TIME)
        ax.set_title("Trip Optimality with Waiting Time")
        ax.set_xlabel(r"Optimality $\frac{T}{\min T}$")
        ax.set_ylabel("Density")
        ax.grid(True)
        #plot data
        sns.histplot(data=data,ax=ax,
                     stat='density',
                     kde=True)
        sns.rugplot(data=data,ax=ax)
        #add mean
        mean_data = np.mean(data)
        ax.axvline(
            mean_data,
            color='red', linestyle='--', linewidth=1,
            label=f'Mean = {mean_data:.2f}'
        )
        ax.legend()
        ax.set_ylim(0,1)

        fig.tight_layout() #fix overlaps

        # show plot
        if show_plot:
            plt.show(block=False)
            plt.pause(0.01) #to ensure that shown

    def plot_vehicle_metrics(self,
                             show_plot = False):
        """
        create and plots a figure with vehicle metrics
        """

        # create figure
        fig = plt.figure(figsize=(12, 8))
        fig.canvas.manager.set_window_title("Environment Vehicle Metrics")
        fig.suptitle("Environment Vehicle Metrics", fontsize=16)
        self._fig_storage['vehicle_metrics'] = fig #store figure

        data = self._vehicle_metrics.get_vehicle_data( #load data here to build ratio
            identifier=DataIdentifier.VEHCILE_TIME_IN_MODE_PER_VEHICLE)
        num_vehicles = data.shape[0]
        num_mode = data.shape[1]
        assert num_mode % 2 == 0, \
            "You have the same amount of modes for driving and for idling - this must be an even number!"
        num_max_pasenger = num_mode//2-1

        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1], width_ratios=[1, num_vehicles])
        ax_mode_avg = fig.add_subplot(gs[0, 0])
        ax_mode_individual = fig.add_subplot(gs[0, 1], sharey=ax_mode_avg)
        ax_num_pandv = fig.add_subplot(gs[1, :])
        ax_pinv = fig.add_subplot(gs[2, :], sharex=ax_num_pandv)

        # do indivudal plots
        ax = ax_mode_avg
        # prepare data into dataframe to do it easier with seaborne (ChatGPT helped here a lot)
        labels = [verb + f" with {i} Passenger{'s' if i != 1 else ''}" for verb in ["Idling", "Driving"] for i in range(0,num_max_pasenger+1)]
        df = pd.DataFrame(data,
                          columns=labels)
        df["Vehicle"] = [f"Vehicle {i+1}" for i in range(df.shape[0])]
        df_long = df.melt(id_vars="Vehicle", var_name="Feature", value_name="Value")
        # do plot
        mean_df = df_long.groupby("Feature")["Value"].mean().reset_index()
        bottom = 0
        colors = sns.color_palette("pastel", len(mean_df))
        for i, row in mean_df.iterrows():
            ax.bar(0, row["Value"], bottom=bottom, color=colors[i], label=row["Feature"])
            bottom += row["Value"]
        ax.set_title("Average Vehicle Use")
        ax.set_ylabel("Simulation Time in h")
        ax.yaxis.set_major_locator(MultipleLocator(60*60*4)) #every 4h a line
        ax.yaxis.set_major_formatter(FuncFormatter(FormatHelper.format_duration_h))
        ax.set_xticks([0])
        ax.set_xticklabels(["Total"])
        ax.grid(axis='y')
        # ax.legend() #other plot will have same legend

        ax = ax_mode_individual
        pivot_df = df_long.pivot(index="Vehicle", columns="Feature", values="Value").fillna(0)
        bottom = np.zeros(len(pivot_df))
        x = np.arange(len(pivot_df))
        for i, col in enumerate(pivot_df.columns):
            ax.bar(x, pivot_df[col], bottom=bottom, label=col, color=colors[i])
            bottom += pivot_df[col].values
        ax.set_title("Indivudal Vehicle Use")
        ax.set_xticks(x)
        ax.set_xticklabels(pivot_df.index)
        ax.set_ylabel("Simulation Time in h")
        ax.yaxis.set_major_locator(MultipleLocator(60*60*4))
        ax.yaxis.set_major_formatter(FuncFormatter(FormatHelper.format_duration_h))
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.grid(axis='y')
        ax.legend()

        ax = ax_num_pandv
        ax_r = ax_num_pandv.twinx()
        colors = sns.color_palette("muted", n_colors=2) #select colors from seaborne
        color_p = colors[0]
        color_v = colors[1]
        #number of passengers riding
        time, data = self._vehicle_metrics.get_vehicle_time_data(
            identifier=DataIdentifier.VEHICLE_NUM_PASSENGER_IN_VEHICLE_AT_TIME_TOTAL)
        ax.step(x=time,y=data,where='post',
                color=color_p, label="#Passengers Riding",linestyle='-')
        #number of passengers waiting
        time, data = self._vehicle_metrics.get_vehicle_time_data(
            identifier=DataIdentifier.LOCATION_WAITING_PASSENGERS_AT_TIME_TOTAL)
        ax.step(x=time,y=data,where='post',
                color=color_p, label="#Passengers Waiting",linestyle='--')
        #number of vehicles driving
        time, data = self._vehicle_metrics.get_vehicle_time_data(
            identifier=DataIdentifier.VEHICLE_NUM_VEHICLE_DRIVING_AT_TIME)
        ax_r.step(x=time,y=data,where='post',
                color=color_v, label="#Vehicles Driving",linestyle='-')
        #number of vehicles idling
        time, data = self._vehicle_metrics.get_vehicle_time_data(
            identifier=DataIdentifier.VEHICLE_NUM_VEHICLE_IDLING_AT_TIME)
        ax_r.step(x=time,y=data,where='post',
                color=color_v, label="#Vehicles Idling",linestyle='--')
        ax.set_title("Number of Passengers and Vehicles Over Simualtion Time")
        self._set_axis_for_simtime(ax)
        ax.set_ylabel("Number of Passengers")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.grid(True, color=color_p, linestyle=':')
        ax_r.set_ylabel("Number of Vehicles")
        ax_r.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax_r.yaxis.grid(True, color=color_v, linestyle=':')
        ax.legend()
        ax_r.legend()

        ax = ax_pinv
        time, data = self._vehicle_metrics.get_vehicle_time_data(
            identifier=DataIdentifier.VEHICLE_NUM_PASSENGER_IN_VEHICLE_AT_TIME_PER_VEHICLE)
        num_vehicles = data.shape[0]
        colors = sns.color_palette("muted", n_colors=num_vehicles) #select colors from seaborne
        for i in range(num_vehicles):
            ax.step(x=time,y=data[i,:],where='post',
                    color=colors[i],linewidth=0.5, label=f"Vehicle {i+1}")
        ax.step(x=time,y=np.mean(data,0),where='post',
                color='red',linewidth=1.5, label=f"Mean")
        ax.set_title("Number of Passengers in Vehicles Over Simulation Time")
        self._set_axis_for_simtime(ax)
        ax.xaxis.grid(True, which='both')
        ax.set_ylabel("Number of Passengers")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.grid(True, linestyle=':')
        ax.legend()

        fig.tight_layout() #fix overlaps

        # show plot
        if show_plot:
            plt.show(block=False)
            plt.pause(0.01) #to ensure that shown

    def plot_calculation_metrics(self,
                                 show_plot=False):
        """plot the calcualtion metrics"""

        # create figure
        fig = plt.figure(figsize=(12, 8))
        fig.canvas.manager.set_window_title("Calculation Time Metrics")
        fig.suptitle("Calculation Time Metrics", fontsize=16)
        self._fig_storage['calculation_time_metrics'] = fig #store figure

        # set up axes
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[3, 1])
        ax_simetime = fig.add_subplot(gs[0, 0])
        ax_hist = fig.add_subplot(gs[0, 1])
        ax_realtime = fig.add_subplot(gs[1, 0])
        ax_realtionship = fig.add_subplot(gs[1, 1])

        # set up colors
        colors = sns.color_palette("muted", n_colors=2) #select colors from seaborne
        color_ctr = colors[0]
        color_env = colors[1]

        # plot individual axes
        ax = ax_simetime
        ax_r = ax_simetime.twinx()
        simtime,cputime = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_CONTROLLER_TIME_AT_SIM_TIME)
        sns.lineplot(x=simtime,y=cputime,ax=ax, #TODO this takes forever, change to something that plots fast for lots ov values
                     label="Controller", color=color_ctr)
        simtime,cputime = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_ENVIRONMENT_TIME_AT_SIM_TIME)
        sns.lineplot(x=simtime,y=cputime,ax=ax,
                     label="Environment", color=color_env)
        self._set_axis_for_simtime(ax)
        self._set_axis_for_computationtime(ax)
        self._set_axis_for_computationtime(ax_r)
        ax.yaxis.grid(True, color=color_ctr, linestyle=':')
        ax_r.yaxis.grid(True, color=color_env, linestyle=':')
        ax.set_title("Computation Time vs. Simulation Time")
        ax.legend()

        ax = ax_realtime
        ax_r = ax_realtime.twinx()
        realtime,cputime = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_CONTROLLER_TIME_AT_REAL_TIME)
        sns.lineplot(x=realtime,y=cputime,ax=ax,
                     label="Controller", color=color_ctr)
        realtime,cputime = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_ENVIRONMENT_TIME_AT_REAL_TIME)
        sns.lineplot(x=realtime,y=cputime,ax=ax,
                     label="Environment", color=color_env)
        self._set_xaxis_for_realtime(ax)
        self._set_axis_for_computationtime(ax)
        self._set_axis_for_computationtime(ax_r)
        ax.yaxis.grid(True, color=color_ctr, linestyle=':')
        ax_r.yaxis.grid(True, color=color_env, linestyle=':')
        ax.set_title("Computation Time vs. Real Time")
        ax.legend()

        ax = ax_hist
        ax.set_box_aspect(1) #make this a perfect square s.t. can see directly if it is 45deg
        cputime_ctr = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_CONTROLLER_TIMES)
        sns.histplot(data=cputime_ctr,ax=ax,
                     stat='density',
                     kde=True,
                     label="Controller",color=color_ctr)
        sns.rugplot(data=cputime_ctr,ax=ax,color=color_ctr)

        ax.set_ylabel("Density")
        self._set_axis_for_computationtime(ax=ax,which='x')
        ax.set_title("Spread of Computation Times")
        ax.legend()

        ax = ax_realtionship
        ax.set_title("Relationship Real and Simulation Time")
        realtime,simtime = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_CONTROLLER_REALTIME_VS_SIMTIME)
        sns.scatterplot(x=realtime,y=simtime,ax=ax,
                        label="Controller",color=color_ctr)
        realtime,simtime = self._calcualtion_metrics.get_time_data(
            identifier=DataIdentifier.CALCULATION_ENVIRONMENT_REALTIME_VS_SIMTIME)
        sns.scatterplot(x=realtime,y=simtime,ax=ax,
                        label="Environment",color=color_env, marker="x")
        self._set_xaxis_for_realtime(ax)
        self._set_axis_for_simtime(ax,which='y')
        ax.legend()

        fig.tight_layout() #fix overlaps

        # show plot
        if show_plot:
            plt.show(block=False)
            plt.pause(0.01) #to ensure that shown

    def save_figure(self,outname:str = None):
        """
        Save all figures to disk
        """
        generate_outname = False
        if outname:
            outname = outname
        else:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            generate_outname = True

        for name,fig in self._fig_storage.items():
            for format in ['png','svg']:
                if generate_outname:
                    outname = f"environment-plot__{name}__{timestamp}"
                fname = f"out/{outname}.{format}"
                fig.savefig(fname=fname,
                    format=format)
                print(f"Saved Plot \"{name}\" as an {format} at {fname}.", flush=True)

    ### PRIVATE
    @staticmethod
    def _set_axis_for_simtime(ax: Axes,
                              which='x'):
        if which=='x':
            ax.set_xlabel("Simulation Time in D HH:MM")
            axis = ax.xaxis
        else:
            ax.set_ylabel("Simulation Time in D HH:MM")
            axis = ax.yaxis
        axis.set_major_formatter(FuncFormatter(FormatHelper.format_time))
        axis.set_major_locator(MultipleLocator(60*60*4)) #major line every 4 hours
        axis.set_minor_locator(MultipleLocator(60*60)) #minor line every h
        axis.grid(True, which='both')
    @staticmethod
    def _set_xaxis_for_realtime(ax: Axes):
        ax.set_xlabel("Real Time in H:MM:SS")
        ax.xaxis.set_major_formatter(FuncFormatter(FormatHelper.format_time_precise))
        ax.xaxis.set_major_locator(MultipleLocator(60*5)) #major line every 5 min
        ax.xaxis.set_minor_locator(MultipleLocator(60)) #major line every min
        ax.xaxis.grid(True, which='both')
    @staticmethod
    def _set_axis_for_computationtime(ax: Axes,
                                      which:str='y'):
        if which=='y':
            ax.set_ylabel("Computation Time in s")
            axis=ax.xaxis
        else:
            ax.set_xlabel("Computation Time in s")
            axis=ax.yaxis
        axis.grid(True)
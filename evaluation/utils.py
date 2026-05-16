"""general utils"""

from pathlib import Path
from typing import Tuple, Optional
import argparse
from argparse import Namespace
import shlex
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import uuid
import alphashape
import numpy as np

from simulation.metrics.passenger_metrics import PassengerMetrics
from simulation.metrics.calculation_metrics import CalculationTimeMetrics
from simulation.geo import Geography, RegionDivision

class ResultsMetricManager:
    """manage different results from one array job consiting of multiple runs"""

    def __init__(self,
                 params: list[str], #used parameters for all results
                 base_dir: str = "out/"
                 ):
        self.params = params
        self.base_dir = base_dir

    def get_path_info(self,
            index: int,
        ) -> Tuple[Optional[str], str]:
        """
        Returns:
            (folder_name_on_disk, description)

        folder_name_on_disk may be None if not found.
        """
        if index < 0 or index >= len(self.params):
            raise ValueError(f"Invalid index {index}. Must be 0-{len(self.params)-1}")

        description = self.params[index]

        # folders look like: metrics__64181763_0__2026-04-20_14-32-45
        base = Path(self.base_dir)
        matches = sorted(base.glob(f"metrics__*_{index}__*"))

        folder = matches[-1].name if matches else None

        return self.base_dir+"/"+folder+"/", description
    
    def get_passengermetric_info(self,
                                 index: int,
        ) -> Tuple[PassengerMetrics, Namespace]:
        """get the passengermetrics and the corresponding info"""
    
        FILE_NAME = "passenger_metrics.h5"

        path, info = self.get_path_info(index)

        return (
            PassengerMetrics.load_from_disk(path+FILE_NAME),
            ArgumentsInterpreter.info_to_arguments(info)
        )
    
class ResultsMetricManualManager:
    """manage different results from manaul runs (with a params dict)"""

    def __init__(self,
                 params: dict[str, str], #dictionary: filename --> used parameters
                 base_dir: str = "out/"
                 ):
        self.params = params
        self.base_dir = base_dir

    def get_path_info(self,
            index: int,
        ) -> Tuple[Optional[str], str]:
        """
        Returns:
            (folder_name_on_disk, description)

        folder_name_on_disk may be None if not found.
        """
        items_list = list(self.params.items())
        filename, description = items_list[index]

        return self.base_dir+"/"+filename+"/", description
    
    def get_passengermetric_info(self,
                                 index: int,
        ) -> Tuple[PassengerMetrics, Namespace]:
        """get the passengermetrics and the corresponding info"""
    
        FILE_NAME = "passenger_metrics.h5"

        path, info = self.get_path_info(index)

        return (
            PassengerMetrics.load_from_disk(path+FILE_NAME),
            ArgumentsInterpreter.info_to_arguments(info)
        )
    def get_calctimemetric_info(self,
                                 index: int,
        ) -> Tuple[CalculationTimeMetrics, Namespace]:
        """get the passengermetrics and the corresponding info"""
    
        FILE_NAME = "calculation_metrics.h5"

        path, info = self.get_path_info(index)

        return (
            CalculationTimeMetrics.load_from_disk(path+FILE_NAME),
            ArgumentsInterpreter.info_to_arguments(info)
        )
    
    
class ArgumentsInterpreter:
    @staticmethod
    def info_to_arguments( info) -> Namespace:
        parser = argparse.ArgumentParser(description="Simulation")

        parser.add_argument(
            "--vehicles",
            type=int,
            default=2000,
            help="Number of vehicles (default: 2000)"
        )
        parser.add_argument(
            "--capacity",
            type=int,
            default=4,
            help="Vehicle capacity (default: 4)"
        )
        parser.add_argument(
            "--controller",
            type=str,
            choices=["rebalancing","rebalancing_demand", \
                    "assign", "assign+wandering", "assign+clustering", "assign+measure",\
                        "taxi+clustering", "taxi"],
            default="assign",
            help="Controller type"
        )
        parser.add_argument(
            "--hubs",
            type=int,
            default=15,
            help="Number of hubs to choose from in the idling behavior"
        )
        parser.add_argument(
            "--comrange",
            type=float,
            default=4.0,
            help="Communication Range Factor: factor by which to scale the default communication range of the assignment controller, default = maximal time distance between central nodes of region"
        )
        parser.add_argument(
            "--rebal_activation",
            type=float,
            default=None,
            help="Activation Period of the Rebalancing, set to None to use maximal travel time between nodes (only for rebalancing controllers)"
        )
        parser.add_argument(
            "--visualize",
            action="store_true",
            help="Enable visualization and set all parameters s.t. have a 5min simulation with BieleGrid"
        )
        args = parser.parse_args(shlex.split(info))
        return args

### PLOTTING UTILS

def plot_region(
        data: dict[uuid.UUID, float],
        geo: Geography,
        regiondiv: RegionDivision,
        title: str = "Region Plot",
        label: str = "Unit",
        info: str ="",
        ax: Axes|None = None,
        fig: Figure|None = None,
):
    """Plot a region with data to region
    
    if ax and fig are given, prints to this axes, otherwise a new plot is generated"""
    if ax is None or fig is None:
        fig, ax = plt.subplots(1,1, figsize=(4,6))

    for region in regiondiv.regions:
        points = np.array([geo.get_location_coordinates(location) for location in regiondiv.regions[region].locations])
        if points.shape[0] < 3:
            continue
        alpha_shape = alphashape.alphashape(points, 0)
        x, y = alpha_shape.exterior.xy
        hull_points = np.column_stack((x, y))

        # Create and add the matplotlib patch
        poly = Polygon(
                        hull_points, 
                        closed=True, 
                        fill=True, 
                        color= plt.cm.viridis(data[region] / max(data.values())), 
                        alpha=0.9, 
                        zorder=0
                    )
        ax.add_patch(poly)

    # cosmetics
    cbar = plt.colorbar(plt.cm.ScalarMappable(cmap='viridis', 
        norm=plt.Normalize(vmin=0, vmax=max(data.values()))),
        ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(label ,rotation=270,labelpad=15)
    ax.set_xlim(-74.02, -73.92)
    ax.set_ylim(40.7, 40.9)
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(title)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')

    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)

    # ---- ADD INFO TEXT BELOW PLOT ----
    if info:
        fig.text(
            0.5, 0.01,  # centered, near bottom
            info,
            ha='center',
            va='bottom',
            fontsize=10
        )
        fig.subplots_adjust(bottom=0.12)  # make space for text
    else:
        fig.tight_layout()

    return fig
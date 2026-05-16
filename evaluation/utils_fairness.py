"""Utilities for fairness evaluation"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from dataclasses import dataclass 
import uuid
import alphashape
import numpy as np
from matplotlib.patches import Polygon
from matplotlib.figure import Figure
import matplotlib as mpl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from simulation.geo import Geography, RegionDivision

def generalized_entropy(
        data: np.ndarray,
        alpha: float = 2,
) -> float:
    """Calculate Generalized Entropy Index
    
    Equation (2) in 2018 Speicher paper"""
    assert data.ndim == 1, "must be 1 dimensional!"
    assert np.all(data >= 0), "all data must be positive"
    assert alpha != 1 and alpha != 0, "alpha not 0, 1"

    n = data.size
    if n == 0:
        return np.nan
    mean = np.mean(data)
    sum = np.sum( np.pow(data/mean,alpha)-1)
    return sum/(n*alpha*(alpha-1))

class BenefitEvaluation:
    """Handles different benefit functions"""

    def __init__(self):
        pass

    def benefit_waiting_time(self,
                             waiting_time):
        """return waiting time benefit according to what object is using"""
        # TODO add a switch based on internal state if multiple functions are used
        return self._benefit_waiting_time(waiting_time)

    def benefit_trip_suboptimality(self,
                                   trip_suboptimality):
        """return trip suboptimality benefit accordin to what object is using"""
        # TODO add a switch based on internal state if multiple functions are used
        return self._benefit_trip_suboptimality(trip_suboptimality)
    
    def benefit_served(self,
                       mask_served: np.ndarray,
                       trip_suboptimality: np.ndarray,
        ):
        """return served benefit
        
        NOTE: the arrays will not have the same dimensions!"""
        assert np.sum(mask_served) == trip_suboptimality.size, "need a trip suboptimality value for every one"

        b_trip_subopt = self.benefit_trip_suboptimality(trip_suboptimality)
        res = np.array(mask_served, dtype=np.float32)
        res[mask_served] = b_trip_subopt

        return res
    
    def plot_benefit_functions(self):
        """plot all used benefit functions"""

        fig, axes = plt.subplots(2,1, figsize=(8,6),
                                 constrained_layout=True)

        # waiting time
        ax: Axes = axes[0]
        data = np.arange(0,20*60,1)
        ax.set_ylabel("Benefit [a.u.]")
        ax.set_xlabel("Waiting Time [s]")
        ax.plot(data, self.benefit_waiting_time(data))
        ax.set_title("Benefit Function for Waiting Time")
        ax.grid(True)

        # trip suboptimality
        ax: Axes = axes[1]
        data = np.arange(1,2,1e-3)
        ax.set_ylabel("Benefit [a.u.]")
        ax.set_xlabel("Trip Suboptimality []")
        ax.plot(data, self.benefit_trip_suboptimality(data))
        ax.set_title("Benefit Function for Trip Suboptimality")
        ax.grid(True)

        plt.show(block=False)

        # final cosmetics
        outputpath = "out/benefit_function_plot.png"
        fig.savefig(outputpath)
        print(f"Stored Benefit Function Plot at '{outputpath}'")

    ### PRIVATE FUNCTIONS ###

    def _benefit_trip_suboptimality(self, data):
        stresslevel = 21
        maxfrustration = 1.25

        # np.exp(stresslevel)*np.exp(-stresslevel*data) #pure exponential

        res = 1 + np.exp(stresslevel*(data-maxfrustration))

        return 1/res

    def _benefit_waiting_time(self, data):
        maxfrustrationtime = 7*60
        k = 1/60

        res = 1+np.exp(k*(data-maxfrustrationtime))

        return 1/res
    
@dataclass
class FairnessRecord:
    """single record of one fairness value"""
    num_vehicles: int
    capacity: int
    controller: str
    num_hubs: int
    unfairness_wt: float
    unfairness_to: float
    unfairness_served: float

class FairnessRecordManager:
    """mange the fairness records"""

    def __init__(self):
        self._storage: list[FairnessRecord] = []

    def append(self,record: FairnessRecord):
        self._storage.append(record)

    def get_overnumvehciles(self,
            capacity: int,
            controller: str,
            type: str,
        ):
        """return unfairness over all num of vehciles"""

        # filter records
        filtered = [
            r for r in self._storage
            if r.capacity == capacity and r.controller == controller
        ]

        # extract num_vehicles
        num_vehicles = np.array([r.num_vehicles for r in filtered])

        # extract unfairness values
        if type == "waiting_time":
            unfairness = np.array([r.unfairness_wt for r in filtered])
        elif type == "trip_optimality":
            unfairness = np.array([r.unfairness_to for r in filtered])
        elif type == "served":
            unfairness = np.array([r.unfairness_served for r in filtered])
        else:
            raise ValueError()

        return num_vehicles, unfairness

def plot_individual_unfairness_all_datasets(
        fairness_record_manager: FairnessRecordManager
    ):
    """plot the indivudal unfairness over all datasets"""

    SCALING = 0.8

    fig, axes = plt.subplots(2,2,figsize=(8*SCALING,6*SCALING), constrained_layout=True)

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "assign": "#009988",
        "assign+wandering": "#0077BB",
        "assign+clustering": "#33BBEE",
        "taxi+clustering": "#999933",
        "taxi": "#DDCC77",
        "rebalancing": "#CC3311",
        "rebalancing_demand": "#EE3377",
    }
    ALPHA = 0.8
    controllers = list(COLORS.keys())

    # WAITING TIME, CAPACITY = 4
    ax: Axes = axes[0][1]
    for controller in controllers:
        x,y = fairness_record_manager.get_overnumvehciles(capacity=4, controller=controller, type="waiting_time")
        ax.scatter(x,y,s=30,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Unfairness")
    ax.set_title("Waiting Time, Capacity=4")
    ax.grid(True)

    # WAITING TIME, CAPACITY = 2
    ax: Axes = axes[1][1]
    for controller in controllers:
        x,y = fairness_record_manager.get_overnumvehciles(capacity=2, controller=controller, type="waiting_time")
        ax.scatter(x,y,s=30,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Unfairness")
    ax.set_title("Waiting Time, Capacity=2")
    ax.grid(True)

    # TRIP SUBOPTIMALITY, CAPACITY = 4
    ax: Axes = axes[0][0]
    for controller in controllers:
        x,y = fairness_record_manager.get_overnumvehciles(capacity=4, controller=controller, type="trip_optimality")
        ax.scatter(x,y,s=30,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Unfairness")
    ax.set_title("Trip Suboptimality, Capacity=4")
    ax.grid(True)

    # WAITING TIME, CAPACITY = 2
    ax: Axes = axes[1][0]
    for controller in controllers:
        x,y = fairness_record_manager.get_overnumvehciles(capacity=2, controller=controller, type="trip_optimality")
        ax.scatter(x,y,s=30,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Unfairness")
    ax.set_title("Trip Suboptimality, Capacity=2")
    ax.grid(True)
    #ax.legend()

    fig.savefig("out/individual_unfairness_all_datasets.png", dpi=300)

def plot_farines_comparisions_paper(
        data_ctrl1: dict[str,dict[uuid.UUID, float]], #dictionary with data for ctrl 1
        data_ctrl2: dict[str,dict[uuid.UUID, float]], 
        ctrl1: str,
        ctrl2: str,
        geo: Geography,
        regiondiv: RegionDivision,
):
    """fairness comparision of 2 controllers"""

    SCALING=2.5
    FIGSIZE = (3.6*SCALING,1.4*SCALING)
    
    fig, axes = plt.subplots(1,4, figsize=FIGSIZE, constrained_layout=True, sharey=True)
    fig.text(0.25, 1.02, ctrl1, ha='center', fontsize=14)
    fig.text(0.75, 1.02, ctrl2, ha='center', fontsize=14)

    #find max in data
    outputs = [[],[]]
    for data in [data_ctrl1, data_ctrl2]:
        outputs[0].extend(list(data["waiting_time"].values()))
        outputs[1].extend(list(data["serviced"].values()))
    max_value_service = max(outputs[1])
    max_value_waiting = max(outputs[0])

    for idx_ctr, data in enumerate([data_ctrl1, data_ctrl2]):
        # SERVICE FAIRNESS
        data_service = data["serviced"]
        ax: Axes = axes[0+idx_ctr*2]
        for region in regiondiv.regions:
            points = np.array([geo.get_location_coordinates(location)
                               for location in regiondiv.regions[region].locations])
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
                            color= plt.cm.viridis(data_service[region] / max_value_service), 
                            alpha=0.9, 
                            zorder=0
                        )
            ax.add_patch(poly)
        ax.set_xlabel(r"Service Unfairness $\mathcal{E}_2(b_S)$")

        # WAITING TIME FAIRNESS
        data_service = data["waiting_time"]
        ax: Axes = axes[1+idx_ctr*2]
        for region in regiondiv.regions:
            points = np.array([geo.get_location_coordinates(location)
                               for location in regiondiv.regions[region].locations])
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
                            color= plt.cm.plasma(data_service[region] / max_value_waiting), 
                            alpha=0.9, 
                            zorder=0
                        )
            ax.add_patch(poly)
        ax.set_xlabel(r"Waiting Time Unfairness $\mathcal{E}_2(b_W)$")
 

    for ax in axes:
        ax.set_xlim(-74.02, -73.91)
        ax.set_ylim(40.7, 40.875)
        ax.set_aspect('equal', adjustable='box')
        # ax.set_xlabel('Longitude')
        # ax.set_ylabel('Latitude')

        ax.set_xticks([])
        ax.set_yticks([])

    #Believe me, this was a battle with an LLM
    ax = axes[3]

    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.transFigure.inverted())

    x = bbox.x1 + 0.02
    w = 0.02
    h = bbox.height / 2
    mid = bbox.y0 + h
    gap = 0.03

    sm1 = mpl.cm.ScalarMappable(
        cmap="viridis",
        norm=mpl.colors.Normalize(0, max_value_service)
    )

    sm2 = mpl.cm.ScalarMappable(
        cmap="plasma",
        norm=mpl.colors.Normalize(0, max_value_waiting)
    )

    cbar1 = fig.colorbar(sm1, cax=fig.add_axes([x, mid + gap/2, w, h - gap/2]))
    cbar2 = fig.colorbar(sm2, cax=fig.add_axes([x, bbox.y0, w, h - gap/2]))

    cbar1.set_label("Service Unfairness", rotation=270, labelpad=15)
    cbar2.set_label("Waiting Time Unfairness", rotation=270, labelpad=15)

    fig.savefig(f"out/paper_figure_fairness_map.png", dpi=300)
    fig.savefig(f"out/paper_figure_fairness_map.svg", dpi=300)


def plot_farines_comparisions_paper_inbetweengroup(
        data_ctrl1: dict[str,dict[uuid.UUID, float]], #dictionary with data for ctrl 1
        data_ctrl2: dict[str,dict[uuid.UUID, float]], 
        ctrl1: str,
        ctrl2: str,
        geo: Geography,
        regiondiv: RegionDivision,
):
    """fairness comparision of 2 controllers
    
    plt mean of benefits since doing inbetween group fairness"""

    SCALING=2.5
    FIGSIZE = (3.6*SCALING,1.4*SCALING)
    
    fig, axes = plt.subplots(1,4, figsize=FIGSIZE, constrained_layout=True, sharey=True)
    fig.text(0.25, 1.02, ctrl1, ha='center', fontsize=14)
    fig.text(0.75, 1.02, ctrl2, ha='center', fontsize=14)

    #find min in data
    outputs = [[],[]]
    for data in [data_ctrl1, data_ctrl2]:
        outputs[0].extend(list(data["waiting_time"].values()))
        outputs[1].extend(list(data["serviced"].values()))
    min_value_service = min(outputs[1])
    min_value_waiting = min(outputs[0])
    min_overall = min(min_value_service,min_value_waiting)

    for idx_ctr, data in enumerate([data_ctrl1, data_ctrl2]):
        # SERVICE FAIRNESS
        data_service = data["serviced"]
        ax: Axes = axes[0+idx_ctr*2]
        for region in regiondiv.regions:
            points = np.array([geo.get_location_coordinates(location)
                               for location in regiondiv.regions[region].locations])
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
                            color= plt.cm.plasma_r((data_service[region]-min_overall)/(1-min_overall)), 
                            alpha=0.9, 
                            zorder=0
                        )
            ax.add_patch(poly)
        ax.set_xlabel(r"Mean Service Benefit $\mu_{\mathcal{P}_i,S}$")

        # WAITING TIME FAIRNESS
        data_service = data["waiting_time"]
        ax: Axes = axes[1+idx_ctr*2]
        for region in regiondiv.regions:
            points = np.array([geo.get_location_coordinates(location)
                               for location in regiondiv.regions[region].locations])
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
                            color= plt.cm.plasma_r((data_service[region]-min_overall)/(1-min_overall)), 
                            alpha=0.9, 
                            zorder=0
                        )
            ax.add_patch(poly)
        ax.set_xlabel(r"Mean Wiating Time Benefit $\mu_{\mathcal{P}_i,W}$")
 

    for ax in axes:
        ax.set_xlim(-74.02, -73.91)
        ax.set_ylim(40.7, 40.875)
        ax.set_aspect('equal', adjustable='box')
        # ax.set_xlabel('Longitude')
        # ax.set_ylabel('Latitude')

        ax.set_xticks([])
        ax.set_yticks([])

    #Believe me, this was a battle with an LLM
    ax = axes[3]

    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.transFigure.inverted())

    x = bbox.x1 + 0.02
    w = 0.02
    h = bbox.height / 2
    mid = bbox.y0 + h
    gap = 0.03

    sm1 = mpl.cm.ScalarMappable(
        cmap="plasma_r",
        norm=mpl.colors.Normalize(min_overall, 1)
    )

    # sm2 = mpl.cm.ScalarMappable(
    #     cmap="plasma",
    #     norm=mpl.colors.Normalize(0, 1)
    # )

    cbar1 = fig.colorbar(sm1, cax=fig.add_axes([x, bbox.y0, w, h*2]))
    # cbar2 = fig.colorbar(sm2, cax=fig.add_axes([x, , w, h - gap/2]))

    cbar1.set_label("Benefit", rotation=270, labelpad=10)
    # cbar2.set_label("Waiting Time Benefit", rotation=270, labelpad=15)

    fig.savefig(f"out/paper_figure_fairness_map_inbetween.png", dpi=300)
    fig.savefig(f"out/paper_figure_fairness_map_inbetween.svg", dpi=300)

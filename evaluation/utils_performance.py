"""utils for performance evaluation"""

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import scienceplots

from evaluation.utils_fairness import FairnessRecordManager

@dataclass
class PerformanceRecord:
    """single record of one performance value"""
    num_vehicles: int
    capacity: int
    controller: str
    num_hubs: int
    num_passenger_served: int
    num_passenger_total: int
    mean_waiting_time: float

class PerformanceRecordManager:
    """mange the performance records"""

    def __init__(self):
        self._storage: list[PerformanceRecord] = []

    def append(self,record: PerformanceRecord):
        self._storage.append(record)

    def get_overnumvehciles(self,
            capacity: int|None,
            controller: str,
            type: str,
        ):
        """return service ratio over all num of vehciles; set to None if want to get all values of that (see in code what suportetd)"""

        # filter records
        filtered = [
            r for r in self._storage
            if (r.capacity == capacity if capacity is not None else True)\
                and (r.controller == controller)
        ]

        # extract num_vehicles
        num_vehicles = np.array([r.num_vehicles for r in filtered])

        # extract data depending on type
        if type == "service_ratio":
            num_p_tot = np.array([r.num_passenger_total for r in filtered], dtype=np.float64)
            num_p_served = np.array([r.num_passenger_served for r in filtered], dtype=np.float64)
            return num_vehicles, num_p_served/num_p_tot
        
        if type == "mean_waiting_time":
            data = np.array([r.mean_waiting_time for r in filtered], dtype=np.float64)
            return num_vehicles, data
        
        raise ValueError()
        
    
def plot_individual_performance_all_datasets(
        record_manager: PerformanceRecordManager
    ):
    """plot the indivudal unfairness over all datasets"""

    SCALING = 1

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
    COLOR_REF = "#000000"
    ALPHA = 0.8
    controllers = list(COLORS.keys())

    """
    Reference values
    Source: Table II of Supplementary Material of https://www.pnas.org/doi/10.1073/pnas.1611675114
    """
    REF_NUM_VEHICLES = [1000,2000,3000]
    REF_SERVICERATIO_CAP4 = [0.603213, 0.937389, 0.979149] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP4 = [258.585, 197.158, 162.45] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_SERVICERATIO_CAP2 = [0.412036, 0.753914, 0.942151] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP2 = [325.386,  288.845, 191.746] #Maximum Waiting Time: 420s, Maxim Delay: 840s

    # SERVICE RATIO, CAPACITY = 4
    ax: Axes = axes[0][0]
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=4, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=1, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,
            label="Reference")
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Service Ratio")
    ax.set_title("Service Ratio, Capacity=4")
    ax.grid(True)

    # SERVICE RATIO, CAPACITY = 2
    ax: Axes = axes[1][0]
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=2, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP2,marker='s',alpha=ALPHA,color=COLOR_REF,
            label="Reference")
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Service Ratio")
    ax.set_title("Service Ratio, Capacity=2")
    ax.grid(True)

    #  MEAN WAITING TIME, CAPACITY = 4
    ax: Axes = axes[0][1]
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=4, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=1, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,
            label="Reference")
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Waiting Time")
    ax.set_title("Mean Waiting Time, Capacity=4")
    ax.grid(True)

    # MEAN WAITING TIME, CAPACITY = 2
    ax: Axes = axes[1][1]
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=2, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP2,marker='s',alpha=ALPHA,color=COLOR_REF,
            label="Reference")
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Waiting Time")
    ax.set_title("Mean Waiting Time, Capacity=2")
    ax.legend()
    ax.grid(True)    

    fig.savefig("out/individual_performance_all_datasets.png", dpi=300)

def plot_perfomance_figure(
        record_manager: PerformanceRecordManager
    ):
    """plot the indivudal unfairness over all datasets"""
    plt.style.use(['science','ieee'])

    SCALING = 2.5 #matches the rebaalancing
    FIGSIZE=(1.75*SCALING,1*SCALING)

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "assign": "#009988",
        #"assign+wandering": "#0077BB",
        #"assign+clustering": "#33BBEE",
        #"taxi+clustering": "#999933",
        #"taxi": "#DDCC77",
        "rebalancing": "#CC3311",
        #"rebalancing_demand": "#EE3377",
    }
    CTRL_LEGENDS = {
        "assign":"No Rebalancing",
        "rebalancing":"Uniform Rebalancing",
    }
    COLOR_REF = "#000000"
    ALPHA = 1
    controllers = list(COLORS.keys())

    """
    Reference values
    Source: Table II of Supplementary Material of https://www.pnas.org/doi/10.1073/pnas.1611675114
    """
    REF_NUM_VEHICLES = [1000,2000,3000]
    REF_SERVICERATIO_CAP4 = [0.603213, 0.937389, 0.979149] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP4 = [258.585, 197.158, 162.45] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_SERVICERATIO_CAP2 = [0.412036, 0.753914, 0.942151] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP2 = [325.386,  288.845, 191.746] #Maximum Waiting Time: 420s, Maxim Delay: 840s

    ### first figure
    fig, axes = plt.subplots(1,2,figsize=FIGSIZE, constrained_layout=True)

    # SERVICE RATIO, CAPACITY = 4
    ax: Axes = axes[0]
    ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
            label="Reference")
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=4, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Ratio $\eta$")
    #ax.set_title("Service Ratio, Capacity=4")
    ax.grid(True)
    ax.legend()

    #  MEAN WAITING TIME, CAPACITY = 4
    ax: Axes = axes[1]
    ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
            label="Reference")
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=4, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Waiting Time $T_W$ [s]")
    #ax.set_title("Mean Waiting Time, Capacity=4")
    ax.grid(True)
    fig.suptitle(r"Performance Comparision for Capacity $c=4$")

    fig.savefig("out/paper_figure_performance_c4.png", dpi=300)
    fig.savefig("out/paper_figure_performance_c4.svg", dpi=300)

    ### second figure
    fig, axes = plt.subplots(1,2,figsize=FIGSIZE, constrained_layout=True)

    # SERVICE RATIO, CAPACITY = 2
    ax: Axes = axes[0]
    ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP2,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
            label="Reference")
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=2, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Ratio $\eta$")
    #ax.set_title("Service Ratio, Capacity=2")
    ax.grid(True)
    ax.legend()

    # MEAN WAITING TIME, CAPACITY = 2
    ax: Axes = axes[1]
    ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP2,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
            label="Reference")
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=2, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Waiting Time $T_W$ [s]")
    #ax.set_title("Mean Waiting Time, Capacity=2")
    ax.grid(True)    

    fig.suptitle(r"Performance Comparision for Capacity $c=2$")

    fig.savefig("out/paper_figure_performance_c2.png", dpi=300)
    fig.savefig("out/paper_figure_performance_c2.svg", dpi=300)

def plot_taxi_figure_new(
        record_manager: PerformanceRecordManager,
    ):
    """plot the indivudal unfairness over all datasets"""
    plt.style.use(['science','ieee'])

    SCALING = 2.5 #matches the rebaalancing
    FIGSIZE=(1.75*SCALING,1*SCALING)

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "assign": "#009988",
        #"assign+wandering": "#0077BB",
        "assign+clustering": "#33BBEE",
        "taxi+clustering": "#999933",
        "taxi": "#DDCC77",
        #"rebalancing": "#CC3311",
        #"rebalancing_demand": "#EE3377",
    }
    CTRL_LEGENDS = {
        "assign":"Ride-Sharing",
        "rebalancing":"Uniform Rebalancing",
        "taxi":"Taxi",
        "taxi+clustering": "Taxi",
        "assign+clustering":"Ride-Sharing",
        "assign+wandering":"Random Walk",
        "rebalancing_demand":"Demand Rebalancing",
    }
    COLOR_REF = "#000000"
    ALPHA = 1
    CONTROLLERS_NOHUB = [("taxi",1,"-."),
                         ("assign",2,"--"),
                         ("assign",4,"-")]
    CONTROLLERS_HUB = [("taxi+clustering",1,"-."),
                         ("assign+clustering",2,"--"),
                         ("assign+clustering",4,"-")]

    """
    Reference values
    Source: Table II of Supplementary Material of https://www.pnas.org/doi/10.1073/pnas.1611675114
    """
    
    ### first figure
    fig, axes = plt.subplots(1,2,figsize=FIGSIZE, constrained_layout=True,
                             sharey=True)

    # WITHOUT HUB SEEKING
    ax: Axes = axes[0]
    # ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
    #         label="Reference")
    for controller, cap, ls in CONTROLLERS_NOHUB:
        x,y = record_manager.get_overnumvehciles(capacity=cap, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=ls,
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller]+f" ($c={cap}$)")
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Ratio $\eta$")
    ax.set_title("Without Rebalancing Stategy")
    ax.grid(True)
    ax.legend(loc="lower right")

    #  WITH HUB SEEKING
    ax: Axes = axes[1]
    # ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
    #         label="Reference")
    for controller, cap, ls in CONTROLLERS_HUB:
        x,y = record_manager.get_overnumvehciles(capacity=cap, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=ls,
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller]+f" ($c={cap}$)")
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Ratio $\eta$")
    #ax.set_title("Service Ratio, Capacity=4")
    ax.legend()
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Ratio $\eta$")
    ax.set_title("With Hub-Seeking Rebalancing")
    ax.grid(True)
    ax.legend(loc="lower right")

    

    #fig.suptitle(f"Service Ratio Comparision")
    fig.savefig("out/paper_figure_taxi_onlyserviceratio.png", dpi=300)
    fig.savefig("out/paper_figure_taxi_onlyserviceratio.svg", dpi=300)

def plot_taxi_figure(
        record_manager: PerformanceRecordManager,
        record_manager_fairness: FairnessRecordManager,
    ):
    """plot the indivudal unfairness over all datasets"""
    plt.style.use(['science','ieee'])

    SCALING = 2.5 #matches the rebaalancing
    FIGSIZE=(3.6*SCALING,1*SCALING)

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "assign": "#009988",
        #"assign+wandering": "#0077BB",
        "assign+clustering": "#33BBEE",
        "taxi+clustering": "#999933",
        "taxi": "#DDCC77",
        "rebalancing": "#CC3311",
        #"rebalancing_demand": "#EE3377",
    }
    CTRL_LEGENDS = {
        "assign":"No Rebalancing",
        "rebalancing":"Uniform Rebalancing",
        "taxi":"Simple Taxi",
        "taxi+clustering": "Taxi with Hub-Seeking",
        "assign+clustering":"Hub-Seeking",
        "assign+wandering":"Random Walk",
        "rebalancing_demand":"Demand Rebalancing",
    }
    LINESTYLES = {
        "assign": "-.",
        "assign+wandering": "-.",
        "assign+clustering": "-.",
        "taxi+clustering": "-",
        "taxi": "-",
        "rebalancing": "--",
        "rebalancing_demand": "-.",
    }
    COLOR_REF = "#000000"
    ALPHA = 1
    controllers = list(COLORS.keys())
    TAXI_CONTROLLERS = ["taxi","taxi+clustering"] #ADJUST HERE TO PLOT TAXIS
    CAP =2 #reference capacity

    """
    Reference values
    Source: Table II of Supplementary Material of https://www.pnas.org/doi/10.1073/pnas.1611675114
    """
    REF_NUM_VEHICLES = [1000,2000,3000]
    REF_SERVICERATIO_CAP4 = [0.603213, 0.937389, 0.979149] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP4 = [258.585, 197.158, 162.45] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_SERVICERATIO_CAP2 = [0.412036, 0.753914, 0.942151] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP2 = [325.386,  288.845, 191.746] #Maximum Waiting Time: 420s, Maxim Delay: 840s

    ### first figure
    fig, axes = plt.subplots(1,4,figsize=FIGSIZE, constrained_layout=True)

    # SERVICE RATIO, CAPACITY = 4
    ax: Axes = axes[0]
    # ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
    #         label="Reference")
    for controller in controllers:
        if controller in TAXI_CONTROLLERS:
            continue
        x,y = record_manager.get_overnumvehciles(capacity=CAP, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    for controller in TAXI_CONTROLLERS:
        x,y = record_manager.get_overnumvehciles(capacity=1, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Ratio $\eta$")
    #ax.set_title("Service Ratio, Capacity=4")
    ax.grid(True)
    ax.legend()

    #  MEAN WAITING TIME, CAPACITY = 4
    ax: Axes = axes[1]
    # ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
    #         label="Reference")
    for controller in controllers:
        if controller in TAXI_CONTROLLERS:
            continue
        x,y = record_manager.get_overnumvehciles(capacity=CAP, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    for controller in TAXI_CONTROLLERS:
        x,y = record_manager.get_overnumvehciles(capacity=1, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                c=COLORS[controller],
                label=CTRL_LEGENDS[controller])
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Waiting Time $T_W$ [s]")
    #ax.set_title("Mean Waiting Time, Capacity=4")
    ax.grid(True)
    fig.suptitle(r"Performance and Fairness Comparision for Reference Taxi")

    # UNFAIRNESS SERVICE RATIO
    ax: Axes = axes[2]
    for controller in controllers:
        if controller in TAXI_CONTROLLERS:
            continue
        x,y = record_manager_fairness.get_overnumvehciles(capacity=CAP, controller=controller, type="served")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=controller)
    for controller in TAXI_CONTROLLERS:
        x,y = record_manager_fairness.get_overnumvehciles(capacity=1, controller=controller, type="served")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=controller)
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Service Unfairness $\mathcal{E}_2(b_S)$")
    ax.grid(True)

    # UNFAIRNESS WAITING TIME
    ax: Axes = axes[3]
    for controller in controllers:
        if controller in TAXI_CONTROLLERS:
            continue
        x,y = record_manager_fairness.get_overnumvehciles(capacity=CAP, controller=controller, type="waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=controller)
    for controller in TAXI_CONTROLLERS:
        x,y = record_manager_fairness.get_overnumvehciles(capacity=1, controller=controller, type="waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,linestyle='-',
                c=COLORS[controller],
                label=controller)
    ax.set_xlabel(r"Fleet Size $N_V$")
    ax.set_ylabel(r"Waiting Time Unfairness $\mathcal{E}_2(b_W)$")
    #ax.set_title("Waiting Time, Capacity=4")
    ax.grid(True)

    fig.suptitle(f"Performance and Fairness Comparision of Taxi Reference to Ride-Sharing with $c={CAP}$")
    fig.savefig("out/paper_figure_taxi.png", dpi=300)
    fig.savefig("out/paper_figure_taxi.svg", dpi=300)

def plot_alldata_figure(
        record_manager_performance: PerformanceRecordManager,
        record_manager_fairness: FairnessRecordManager,
    ):
    """plot the indivudal unfairness over all datasets"""
    plt.style.use(['science','ieee'])

    SCALING = 2.5 #matches the rebaalancing
    FIGSIZE=(3.6*SCALING,1*SCALING) #single column: 1.75

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "assign": "#009988",
        "assign+wandering": "#0077BB",
        "assign+clustering": "#33BBEE",
        # "taxi+clustering": "#999933",
        # "taxi": "#DDCC77",
        "rebalancing": "#CC3311",
        "rebalancing_demand": "#EE3377",
    }
    LINESTYLES = {
        "assign": "--",
        "assign+wandering": "-.",
        "assign+clustering": "-.",
        # "taxi+clustering": ":",
        # "taxi": ":",
        "rebalancing": "-",
        "rebalancing_demand": "-",
    }
    CTRL_LEGENDS = {
        "assign":"No Rebalancing",
        "rebalancing":"Uniform Rebalancing",
        "assign+clustering":"Hub-Seeking",
        "assign+wandering":"Random Walk",
        "rebalancing_demand":"Demand Rebalancing",
    }
    COLOR_REF = "#000000"
    ALPHA = 0.8
    controllers = list(COLORS.keys())

    """
    Reference values
    Source: Table II of Supplementary Material of https://www.pnas.org/doi/10.1073/pnas.1611675114
    """
    REF_NUM_VEHICLES = [1000,2000,3000]
    REF_SERVICERATIO_CAP4 = [0.603213, 0.937389, 0.979149] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP4 = [258.585, 197.158, 162.45] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_SERVICERATIO_CAP2 = [0.412036, 0.753914, 0.942151] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP2 = [325.386,  288.845, 191.746] #Maximum Waiting Time: 420s, Maxim Delay: 840s

    ### FIGURES ###
    for cap in [4,2]:
        fig, axes = plt.subplots(1,4,figsize=FIGSIZE, constrained_layout=True)

        # PERFORMANCE SERVICE RATIO
        ax: Axes = axes[0]
        ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
                label="Reference")
        for controller in controllers:
            x,y = record_manager_performance.get_overnumvehciles(capacity=cap, controller=controller, type="service_ratio")
            ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                    c=COLORS[controller],
                    label=CTRL_LEGENDS[controller])
        ax.set_xlabel(r"Fleet Size $N_V$")
        ax.set_ylabel(r"Service Ratio $\eta$")
        #ax.set_title("Service Ratio, Capacity=4")
        ax.grid(True)
        if cap == 2:
            ax.legend()

        # PERFORMANCE MEAN WAITING TIME
        ax: Axes = axes[1]
        ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,linestyle='--',
                label="Reference")
        for controller in controllers:
            x,y = record_manager_performance.get_overnumvehciles(capacity=cap, controller=controller, type="mean_waiting_time")
            ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                    c=COLORS[controller],
                    label=CTRL_LEGENDS[controller])
        ax.set_xlabel(r"Fleet Size $N_V$")
        ax.set_ylabel(r"Waiting Time $T_W$ [s]")
        #ax.set_title("Mean Waiting Time, Capacity=4")
        ax.grid(True)

        # UNFAIRNESS SERVICE RATIO
        ax: Axes = axes[2]
        for controller in controllers:
            x,y = record_manager_fairness.get_overnumvehciles(capacity=cap, controller=controller, type="served")
            ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                    c=COLORS[controller],
                    label=controller)
        ax.set_xlabel(r"Fleet Size $N_V$")
        ax.set_ylabel(r"Service Unfairness $\mathcal{E}_2(b_S)$")
        ax.grid(True)

        # UNFAIRNESS WAITING TIME
        ax: Axes = axes[3]
        for controller in controllers:
            x,y = record_manager_fairness.get_overnumvehciles(capacity=cap, controller=controller, type="waiting_time")
            ax.plot(x,y,marker='o',alpha=ALPHA,linestyle=LINESTYLES[controller],
                    c=COLORS[controller],
                    label=controller)
        ax.set_xlabel(r"Fleet Size $N_V$")
        ax.set_ylabel(r"Waiting Time Unfairness $\mathcal{E}_2(b_W)$")
        #ax.set_title("Waiting Time, Capacity=4")
        ax.grid(True)

        
        fig.suptitle(f"Performance and Fairness Comparision for Capacity $c={cap}$")
        fig.savefig(f"out/paper_figure_performance_fairness_c{cap}.png", dpi=300)
        fig.savefig(f"out/paper_figure_performance_fairness_c{cap}.svg", dpi=300)

    

def plot_individual_performance_all_taxi(
        record_manager: PerformanceRecordManager
    ):
    """plot the indivudal unfairness over all taxi controllers"""

    SCALING = 1

    fig, axes = plt.subplots(1,2,figsize=(8*SCALING,6*SCALING), constrained_layout=True)

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "taxi+clustering": "#999933",
        "taxi": "#DDCC77",
    }
    COLOR_REF = "#000000"
    ALPHA = 0.8
    controllers = list(COLORS.keys())

    """
    Reference values
    Source: Table II of Supplementary Material of https://www.pnas.org/doi/10.1073/pnas.1611675114
    """
    REF_NUM_VEHICLES = [1000,2000,3000]
    REF_SERVICERATIO_CAP4 = [0.603213, 0.937389, 0.979149] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP4 = [258.585, 197.158, 162.45] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_SERVICERATIO_CAP2 = [0.412036, 0.753914, 0.942151] #Maximum Waiting Time: 420s, Maxim Delay: 840s
    REF_MEANWAITINGTIME_CAP2 = [325.386,  288.845, 191.746] #Maximum Waiting Time: 420s, Maxim Delay: 840s

    # SERVICE RATIO, CAPACITY = 4
    ax: Axes = axes[0]
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=None, controller=controller, type="service_ratio")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.plot(REF_NUM_VEHICLES,REF_SERVICERATIO_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,
            label="Reference Capacity 4")
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Service Ratio")
    ax.set_title("Service Ratio, Capacity=4")
    ax.grid(True)

    #  MEAN WAITING TIME, CAPACITY = 4
    ax: Axes = axes[1]
    for controller in controllers:
        x,y = record_manager.get_overnumvehciles(capacity=None, controller=controller, type="mean_waiting_time")
        ax.plot(x,y,marker='o',alpha=ALPHA,
                c=COLORS[controller],
                label=controller)
    ax.plot(REF_NUM_VEHICLES,REF_MEANWAITINGTIME_CAP4,marker='s',alpha=ALPHA,color=COLOR_REF,
            label="Reference Capacity 4")
    ax.set_xlabel("Number of Vehciles")
    ax.set_ylabel("Waiting Time")
    ax.set_title("Mean Waiting Time, Capacity=4")
    ax.legend()
    ax.grid(True)  

    fig.savefig("out/individual_performance_all_datasets.png", dpi=300)
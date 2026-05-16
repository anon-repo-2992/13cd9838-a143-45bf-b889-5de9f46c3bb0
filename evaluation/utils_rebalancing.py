import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
import scienceplots

from simulation.metrics.rebalancing_metrics import RebalancingMetrics
from simulation.metrics.metric_plot import MetricPlot

def plot_rebalancing_paper(
        data: dict[str,RebalancingMetrics]
):
    plt.style.use(['science','ieee'])
    SCALE=2.5
    FIGSIZE=(1.75*SCALE,1.25*SCALE)

    COLORS = { #https://sronpersonalpages.nl/~pault/#sec:qualitative, figure 3
        "assign": "#009988",
        "assign+wandering": "#0077BB",
        "assign+clustering": "#33BBEE",
        "taxi+clustering": "#999933",
        "taxi": "#DDCC77",
        "rebalancing": "#CC3311",
        "rebalancing_demand": "#EE3377",
    }
    CTRL_LEGENDS = {
        "assign":"No Rebalancing",
        "rebalancing":"Uniform Rebalancing",
        "assign+clustering":"Hub-Seeking",
        "assign+wandering":"Random Walk",
        "rebalancing_demand":"Demand Rebalancing",
    }

    fig, ax = plt.subplots(1, 1, figsize=FIGSIZE, constrained_layout=True)
    fig.canvas.manager.set_window_title("Rebalancing Controller")

    for ctr,rebalm in data.items():

        # get data
        timestamps = rebalm._get_timestamps_storage()
        data_timestamps = np.array(timestamps)
        data_spots = rebalm._get_spots_storage()
        data_target = rebalm._get_targetdist_storage()
        if np.all(data_target == RebalancingMetrics._INT_VALUE_NO_ENTRY):
             # having target dist
            l1_errors_spots = np.abs(data_spots - data_target)
        else:
             # having uniform demand
            l1_errors_spots = np.abs(data_spots - np.mean(data_spots,axis=0))
        

        # plot
        _plot_2d_data_spread(
            ax=ax, timestamps=data_timestamps, data=l1_errors_spots,
            color=COLORS[ctr], desc=r"$\mathcal{L}1$ Error",
            title=CTRL_LEGENDS[ctr],
        )

    # cosmetics
    MetricPlot._set_axis_for_simtime(ax,which='x')
    ax.set_ylabel(r"$\mathcal{L}1$ Error $\left\vert s_i - \sigma_i\right\vert \ i=1,\ldots,N_R$")
    ax.set_title("Evolution of Free Spot Spread over Regions")
    ax.legend(loc="upper left")
    ax.grid(True)

    fig.savefig("out/paper_plot_rebalancing.png",dpi=300)
    fig.savefig("out/paper_plot_rebalancing.svg",dpi=300)


def _plot_2d_data_spread(ax: Axes, timestamps, data, color: str,desc: str,
                         title: str,):
        # prepare data
        min_err = np.min(data, axis=0)         # shape: (n_timepoints,)
        max_err = np.max(data, axis=0)         # shape: (n_timepoints,)
        qlow = np.quantile(data, 0.05, axis=0)  # shape: (n_timepoints,)
        qhigh = np.quantile(data, 0.95, axis=0)
        mean = np.mean(data,axis=0)

        # plot
        ax.fill_between(timestamps, qlow, qhigh, alpha=0.2, label=r"5-95\% Quantile", color=color)
        ax.plot(timestamps, mean, label=f"Mean {desc} "+title,linestyle='-', color=color)
        #ax.plot(timestamps, min_err, linestyle='.', color=color, alpha=0.6, label='Min/Max')
        ax.plot(timestamps, max_err, linestyle=':', color=color, alpha=0.5, linewidth=0.5, label="Max")
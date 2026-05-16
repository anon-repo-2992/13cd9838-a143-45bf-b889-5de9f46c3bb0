from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import networkx as nx

def generate_stochastic_matrix(n: int, p: float = None, fully_connected = False):
    """
    Generate an n x n row-stochastic matrix that corresponds to a 
    strongly connected directed graph.

    p is the probability that a verticy has an edge

    Generated with ChatGPT and adjusted
    """

    # Generate a strongly connected directed graph
    if p is None:
        p=1/n #initialize some probabiltiy
    if fully_connected:
        p=1
    while True:
        G = nx.gnp_random_graph(n, p, directed=False)
        G=G.to_directed()
        if nx.is_strongly_connected(G):
            break
        p += 0.01 #increase probabiltiy


    # Create stochastic matrix
    A = np.zeros((n, n))
    for i in range(n):
        neighbors = list(G.successors(i))
        probs = np.ones(len(neighbors))
        probs /= probs.sum()  # Normalize to make row-stochastic
        for j, p in zip(neighbors, probs):
            A[i, j] = p

    if fully_connected:
        assert check_fully_connected_stochastic(A)

    return A, G

def check_fully_connected_stochastic(A):
    """check if a stochastic matrix is actually fully connected"""
    mask = ~np.eye(A.shape[0], dtype=bool)
    return np.all(A[mask] > 0.0)

def generate_initial_conditions(
        N_nodes: int, #amount of nodes in the graph
        N_vehicles: int, #amount of vehicles in total
        DISTRIBUTION_ASSUMPTION_HOLDS: bool, #whether the assumption must hold
        FULLY_CONNECTED_GRAPH: bool, #whether the resulting graph needs to be fully connected
        vehicle_capacity: int = 4, #capacity of a vehicle
        p_vehicle_empty: float  = 0.2, #probability that a vehicle is empty ~> vehicles that can actually be moved
        seed=42,
) -> dict[str, int|np.ndarray]:
    
    USE_DISCRETE_TARGET_DIST = False #holds general for non-negative target distributions
    
    A,G = generate_stochastic_matrix(n=N_nodes,p=min(1,2/N_nodes),
                                fully_connected = FULLY_CONNECTED_GRAPH)

    rng = np.random.default_rng(seed=seed)
    target_distribution = None

    while target_distribution is None:
        # generate initial conditions
        spots_per_vehicle = rng.integers(low=0,high=vehicle_capacity,size=N_vehicles) #amount of free seats = spots per vehicle
        mask = rng.random(spots_per_vehicle.shape) < p_vehicle_empty
        spots_per_vehicle[mask] = vehicle_capacity
        # genrate matching from vehicles to nodes

        vehicle_location = rng.choice(a=range(N_nodes),size=N_vehicles,replace=True)
        # fill in actual state vectors
        spots = np.zeros(N_nodes,dtype=np.int_) #amount of spots per node (free and flexible)
        vehicles = np.zeros(N_nodes,dtype=np.int_) # amount of vehicles per node (free and flexible)
        vehicles_empty = np.zeros(N_nodes,dtype=np.int_) #amount of vehicles per node that do not have any people it --> the ones that can actually be moved
        for node in range(N_nodes):
            mask = vehicle_location == node
            vehicles[node] = np.sum(mask)
            vehicles_empty[node] = np.sum(spots_per_vehicle[mask] == vehicle_capacity)
            spots[node] = np.sum(spots_per_vehicle[mask])
        assert np.sum(spots_per_vehicle) == np.sum(spots), "spots got lost"
        assert N_vehicles == np.sum(vehicles), "vehicles got lost"
        
        # check if the asignment fullfills the assumption
        if not DISTRIBUTION_ASSUMPTION_HOLDS:
            break
        
        # try generating amount of nodes target distributions
        num_tries = N_nodes**2
        for idx in range(num_tries):
            # discrete
            if USE_DISCRETE_TARGET_DIST:
                target_distribution = rng.multinomial(spots.sum(),
                                            [1/spots.size]*spots.size, size=1).reshape(-1,)
            else:
                # real
                target_distribution = rng.random(spots.size)
                target_distribution *=  spots.sum() / target_distribution.sum()
            # make a mean target distribution to sanity check this
            # target_distribution = np.zeros(spots.shape) + np.mean(spots)
            if np.all(spots - vehicle_capacity*vehicles_empty < np.floor(target_distribution + vehicle_capacity - 1e-6)):
                break
        if idx == num_tries-1:
            target_distribution = None

    if not DISTRIBUTION_ASSUMPTION_HOLDS: #boah, this feels like a goto
        # generate some target distirbution (and just hope that it works)
        target_distribution = rng.multinomial(spots.sum(),
                                        [1/spots.size]*spots.size, size=1).reshape(-1,)
    else:
        assert np.all(spots - vehicle_capacity*vehicles_empty < np.floor(target_distribution + vehicle_capacity - 1e-6)), \
            "The assumption should hold yet it does not. This is why we cannot have nice things."

    return {
        "graph": G,
        "vehicles_empty": vehicles_empty,
        "spots": spots,
        "target_distirbution_spots": target_distribution
    }

### PLOTTING

def plot_directed_graph(G, layout='spring', node_size=500,
                        node_values=None):
    """
    Visualize a directed graph using NetworkX and Matplotlib.

    Created with ChatGPT
    
    Args:
        G: A NetworkX DiGraph
        layout: One of 'spring', 'circular', 'kamada_kawai'
        node_size: Size of the nodes in the plot
    """
    if layout == 'spring':
        pos = nx.spring_layout(G)
    elif layout == 'circular':
        pos = nx.circular_layout(G)
    elif layout == 'kamada_kawai':
        pos = nx.kamada_kawai_layout(G)
    else:
        raise ValueError(f"Unknown layout '{layout}'")
    
    # Set labels
    if node_values is not None:
        labels = {node: f"({node}): {node_values[node]}" for node in G.nodes()}
    else:
        labels = {node: str(node) for node in G.nodes()}

    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=node_size)
    nx.draw_networkx_edges(G, pos, edge_color='gray', arrows=True, arrowsize=20)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=12, font_color='black')
    plt.title("Directed Graph (Strongly Connected)")
    plt.axis('off')
    plt.tight_layout()
    plt.show(block=False)

def plot_2d_data_spread(ax: Axes, data, color: str,desc: str):
        # prepare data
        min_err = np.min(data, axis=1)         # shape: (n_timepoints,)
        max_err = np.max(data, axis=1)         # shape: (n_timepoints,)
        qlow = np.quantile(data, 0.05, axis=1)  # shape: (n_timepoints,)
        qhigh = np.quantile(data, 0.95, axis=1)
        mean = np.mean(data,axis=1)

        # plot
        iterations = range(data.shape[1])
        ax.fill_between(iterations, qlow, qhigh, alpha=0.1, label='5-95% Quantile', color=color)
        ax.plot(iterations, mean, label=f"Mean {desc}", color=color)
        ax.plot(iterations, min_err, linestyle=':', color=color, alpha=0.6, label='Min/Max')
        ax.plot(iterations, max_err, linestyle=':', color=color, alpha=0.6)

def plot_experiments(
        ax: Axes,
        results: list[dict],
):
    N_experiments = len(results)

    if N_experiments == 1:
        result = results[0]
        data_spots: np.ndarray = result["spots"]
        data_vehicles_empty: np.ndarray = result["vehicles_empty"]
        target_distribution: np.ndarray = result["target_spot_distribution"]
        vehicle_capacity: int = result["vehicle_capacity"]

        iterations = range(data_spots.shape[0])
        num_nodes = data_spots.shape[1]

        ax.axhspan(-vehicle_capacity-1,
                  vehicle_capacity+1,
                   facecolor='blue', alpha=0.3, label="(Conservative) Convergence Interval")
        
        for node in range(num_nodes):
            ax.step(iterations, data_spots[:,node] - target_distribution[node],
                    where='post',linewidth=0.5, color='blue', linestyle='-') #label=f"Node {i+1} #add this for node labling
        ax.plot(iterations, np.var(data_spots - target_distribution,ddof=1,axis=1),
                 color='blue', linewidth=1, label=r"Empirical Variance of $s_i - \sigma_i$", linestyle='--')
       
        ax.set_ylabel('Difference Spot - Target Distribution')
        # ax_right.set_ylabel('Number of Free Vehicles')
        
    else:
        # calculate errors
        error_spots = data_spots - np.mean(data_spots,axis=0)
        l_errors_spots = np.max(np.abs(error_spots),axis=0)
        # l_errors_spots = np.linalg.norm(error_spots,ord=ORDER_ERROR_PLOT,axis=0) #aggregate over nodes
        # if ORDER_ERROR_PLOT == 1 or ORDER_ERROR_PLOT == 2:
        #     l_errors_spots = l_errors_spots / len(error_spots)
        #     additional_text = "(maximal per vehicle)"
        plot_2d_data_spread(ax=ax, data=l_errors_spots, color='blue', desc=f"$\\max_i L_{1}$ Error Spot $s_i$")

        # error_vehicles= data_vehicles_empty - np.mean(data_vehicles_empty,axis=0)
        # l_errors_vehicles = np.max(np.abs(error_vehicles),axis=0)
        # # l_errors_vehicles = np.linalg.norm(error_vehicles,ord=ORDER_ERROR_PLOT,axis=0) #aggregate over nodes
        # # if ORDER_ERROR_PLOT == 1 or ORDER_ERROR_PLOT == 2:
        # #     l_errors_vehicles = l_errors_vehicles / len(error_vehicles)
        # #     additional_text = "(per vehicle)"
        # plot_2d_data_spread(ax=ax, data=l_errors_vehicles, color='green', desc=f"$\max_i L_{1}$ Error Vehicles $f_i$")

        # cosmetics
        ax.set_ylabel('Error')
        # ax_right.set_ylabel('Number of Free Vehicles')

    #comon cosmetics
    ax.set_title(f"Rebalancing: Free Spots Evolution")
    ax.set_xlabel("Iteration $k$")
    ax.legend()
    ax.grid(True)
                

    #fig.suptitle("Convergence for different Selection and Update Variants")
    plt.tight_layout()
    plt.show()
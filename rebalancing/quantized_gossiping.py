from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import networkx as nx
import scienceplots

class RebalancingAlgorithm:
    """(static) rebalancing algorithm"""

    N_INTERATIONS_MAX = 200 #maximal value

    DEBUG_PRINT = False

    def __init__(
            self,
            vehicles_empty: np.ndarray, #1D array of empty vehicles
            spots: np.ndarray, #1D array of all spots
            vehicle_capacity: int, #capacity per vehicle
            graph: nx.Graph, #region graph
            target_spot_distribution: np.ndarray = None, #target spot distribution, if none: assume uniform
            #edge_selection_policy: str = "uniform", #how to select edges ($\mathcal{P}_{E_R}$)
    ):
        """initialization"""

        # assert that the shape is right
        assert spots.ndim == 1 and vehicles_empty.ndim == 1
        assert spots.size == vehicles_empty.size == len(graph.nodes())
        if graph.is_directed():
            assert nx.is_strongly_connected(graph)
        else:
            assert nx.is_connected(graph)

        if target_spot_distribution is None:
            target_spot_distribution = np.zeros((spots.size,)) #target distribution of 0 corresponds to uniform distribution
        else:
            assert target_spot_distribution.ndim == 1
            assert target_spot_distribution.size == spots.size
            assert np.isclose(np.sum(target_spot_distribution),np.sum(spots))

        self._rng = np.random.default_rng(seed=42)  

        self._num_regions = spots.size
        self._vehicles_empty_init = vehicles_empty
        self._spots_init = spots
        self._vehicle_capacity = vehicle_capacity
        self._graph = graph
        self._target_spots = target_spot_distribution

    def run(
            self,
    ) -> dict[str, np.ndarray]:
        """Run a (static) version of the rebalancing algorith"""
        # set up variables
        spots = self._spots_init.copy()
        vehicles_empty = self._vehicles_empty_init.copy()

        storage_spots = []
        storage_vehicles = []

        # run loop
        for interation in tqdm(range(self.N_INTERATIONS_MAX),desc="Control Loop", leave=False):
            if __debug__:
                RebalancingAlgorithm._debug_print(f"Iteration {interation}")

            # add stuff to storage
            storage_spots.append(spots.copy())
            storage_vehicles.append(vehicles_empty.copy())

            self.single_iteration(spots,vehicles_empty,return_requests=False)

        # return
        res_spots = np.empty((self.N_INTERATIONS_MAX,self._num_regions),dtype=np.int_)
        res_vehciles_empty = res_spots.copy()
        for idx, spots, vehicles_empty in zip(range(self.N_INTERATIONS_MAX), storage_spots, storage_vehicles):
            res_spots[idx,:] = spots
            res_vehciles_empty[idx,:] = vehicles_empty

        return {
            "spots": res_spots,
            "vehicles_empty": res_vehciles_empty,
            "target_spot_distribution": self._target_spots.copy(),
            "vehicle_capacity": self._vehicle_capacity,
        }
    
    def single_iteration(
            self,
            spots: np.ndarray,
            vehicles_empty: np.ndarray,
            return_requests: bool = True
    ):
        """do a single iteration, if desired can return in a request format
        
        useful if called from outside"""

        ### (1) Edge Selection ###
        selected_edges = self._select_edges_delta_seats(
            vehicles_empty, spots,
        )
        
        ### (2) Update Edges ###
        requests = self._update_edges_spots(
            spots, vehicles_empty,selected_edges,
            return_requests=return_requests,
        )

        if return_requests:
            return requests
        
    def update_target_dist(self,
                           target_distribution: np.ndarray):
        """update the target distribution"""
        assert self._target_spots.shape == target_distribution.shape
        self._target_spots = target_distribution

    ### PRIAVTE ###
    def _select_edges_delta_seats(self,
                                  vehicles_empty, spots,
    ) -> list[tuple[int,int]]:
        """Select edges where edges with a higher spot delta are more likely
        
        returns a list of edges (as tuples of nodes)"""

        DISTRIBUTION = 'greedy'

        selected_edges = []
        edges_with_vehicles = [
            (i,j) for i,j in self._graph.edges()
            if vehicles_empty[i] + vehicles_empty[j] > 0
        ]
        # build probabilities
        probabilities = np.zeros(shape=len(edges_with_vehicles))
        if DISTRIBUTION == 'uniform':
            probabilities += 1
            probabilities /= len(edges_with_vehicles)
        for i, edge in enumerate(edges_with_vehicles):
            node_i = edge[0]
            node_j = edge[1]
            if DISTRIBUTION == 'greedy':
                probabilities[i] = max(
                    ((spots[node_i] - self._target_spots[node_i]) - (spots[node_j] - self._target_spots[node_j]))**2
                    ,0.5) #ensure non-zero probability by counting a spot difference of 0 as 1/2
                # NOTE: this is the implemented greeedy probability distribution; could change here if want something different 
        
        # draw until cannot draw anymore
        while(len(edges_with_vehicles)>0):
            probabilities = probabilities / np.sum(probabilities, dtype=float) #normalize, need to do at every step as elements are removed
            edge = self._rng.choice(a=edges_with_vehicles,size=1,replace=False,p=probabilities)[0]
            selected_edges.append(edge)
            # filter out edges witch have this edge
            forbidden_nodes = set(edge)
            index_allowed_edges = [
                index for index, (i,j) in enumerate(edges_with_vehicles)
                if i not in forbidden_nodes and j not in forbidden_nodes
            ]
            probabilities = probabilities[index_allowed_edges]
            edges_with_vehicles = [edges_with_vehicles[i] for i in index_allowed_edges]
        return selected_edges
    
    def _update_edges_spots(
            self,
            spots,vehicles_empty,edges,
            use_epsilon: bool= True,
            return_requests: bool = False,
        ):
        """Update an edge selection aka. move vehciles based on spots values
        
        modifies the arrays spots and vehicles in palce"""

        requests = []        
        for edge in edges:
            i = edge[0]
            j = edge[1]

            # do not do anything if values are correct
            # if spots[i] - self._target_spots[i] == 0\
            #     and spots[j] - self._target_spots[j] == 0: #already at target
            #     # print(f"Edge ({i},{j}) is already balanced in terms of seats!")
            #     continue

            #find direction s.t. alwaysmove a vehicle from src to dst
            if spots[i] - self._target_spots[i] >= spots[j] - self._target_spots[j]:
                node_src = i
                node_dst = j
                if __debug__:
                    did_swap = False
            else:
                node_src = j
                node_dst = i
                if __debug__:
                    did_swap = True
            
            # move as many vehicles s.t. the difference in spots is minimized (and smaller)
            # implemented as brute force
            move_best = 0
            move_best_value = np.abs(
                        spots[node_src] - self._target_spots[node_src]
                        - (spots[node_dst] - self._target_spots[node_dst])
                    )
            for move in range(1,vehicles_empty[node_src]+1): #why +1: upper bound is exclusive
                move_value = np.abs(
                        spots[node_src] - self._target_spots[node_src] -move*self._vehicle_capacity 
                        - (spots[node_dst] - self._target_spots[node_dst] + move*self._vehicle_capacity)
                    )
                if use_epsilon: #this corresponds to the little epsilon in the formulation as we starting wtih low moves
                    if move_value <= move_best_value:
                        move_best_value = move_value
                        move_best = move
                else:
                    if move_value < move_best_value:
                        move_best_value = move_value
                        move_best = move

            # move by best move: update spots and vehicles
            spots[node_src] -= move_best*self._vehicle_capacity
            spots[node_dst] += move_best*self._vehicle_capacity
            vehicles_empty[node_src] -= move_best
            vehicles_empty[node_dst] += move_best

            if return_requests:
                requests.append({
                    'src': node_src,
                    'dst': node_dst,
                    'amount': move_best
                })
            if __debug__:
                debug_text = f"\tMove {move_best} from region {node_src} --> {node_dst}\n"\
                    + f"\t\tSrc Spot Difference: {spots[node_src]+move_best*self._vehicle_capacity - self._target_spots[node_src]:.1f} --> {spots[node_src]- self._target_spots[node_src]:.1f}\n"\
                    + f"\t\tSrc Vehicles: {vehicles_empty[node_src]+move_best} --> {vehicles_empty[node_src]}\n"\
                    + f"\t\tDst Spot Difference: {spots[node_dst]+move_best*self._vehicle_capacity- self._target_spots[node_dst]:.1f} --> {spots[node_dst]- self._target_spots[node_dst]:.1f}\n"\
                    + f"\t\tDst Vehicles: {vehicles_empty[node_dst]+move_best} --> {vehicles_empty[node_dst]}\n"\
                    + f"\t\tDid Swap: {did_swap}"
                RebalancingAlgorithm._debug_print(debug_text)
        
        return requests


    def _debug_print(txt: str):
        if RebalancingAlgorithm.DEBUG_PRINT:
            print(txt,flush=True)



import random
import heapq
import time
from typing import List, Tuple, Callable, Optional, Dict
import statistics

# Goal state of the 8-puzzle
GOAL_STATE: List[int] = [1, 2, 3, 4, 5, 6, 7, 8, 0] #0 is blank


# Check if a puzzle state is solvable
def is_solvable(state: List[int]) -> bool:
    tiles = [tile for tile in state if tile != 0]
    inversions = 0
    for i in range(len(tiles)):
        for j in range(i + 1, len(tiles)):
            if tiles[i] > tiles[j]:
                inversions += 1
    return (inversions % 2) == 0


# Generate a random solvable puzzle state
def generate_random_state(seed: Optional[int] = None) -> List[int]:
    if seed is not None:
        random.seed(seed)
    while True:
        random_state = random.sample(range(9), 9)
        if is_solvable(random_state):
            return random_state



# Return all valid neighbor states by sliding the blank tile
def get_neighbors(state: List[int]) -> List[List[int]]:
    neighbors = []
    blank_index = state.index(0)
    blank_row, blank_col = divmod(blank_index, 3)
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)] #up, down, left, right
    for row_offset, direction_offset in moves:
        new_row, new_col = blank_row + row_offset, blank_col + direction_offset
        if 0 <= new_row < 3 and 0 <= new_col < 3:
            new_index = new_row * 3 + new_col
            new_state = state.copy()
            new_state[blank_index], new_state[new_index] = new_state[new_index], new_state[blank_index]
            neighbors.append(new_state)
    return neighbors


# Hamming distance heuristic
def hamming(state: List[int]) -> int:
    return sum(1 for index, value in enumerate(state) if value != 0 and value != GOAL_STATE[index])


# Precompute goal positions for Manhattan heuristic
_GOAL_POS: Dict[int, Tuple[int, int]] = {tile: divmod(index, 3) for index, tile in enumerate(GOAL_STATE)}


# Manhattan distance heuristic
def manhattan(state: List[int]) -> int:
    total_distance = 0
    for current_distance, tile in enumerate(state):
        if tile == 0:
            continue
        row, col = divmod(current_distance, 3)
        goal_row, goal_col = _GOAL_POS[tile]
        total_distance += abs(row - goal_row) + abs(col - goal_col)
    return total_distance


# Store results of a single A* search
class SearchResult:
    def __init__(self, path, nodes_expanded, nodes_generated, cost, time_elapsed):
        self.path = path
        self.nodes_expanded = nodes_expanded
        self.nodes_generated = nodes_generated
        self.cost = cost
        self.time_elapsed = time_elapsed


# A* search algorithm
def a_star(start_state: List[int],
           heuristic: Callable[[List[int]], int],
           max_expansions: Optional[int] = None) -> SearchResult:

    start_time = time.perf_counter()

    start_state_tuple = tuple(start_state)
    if start_state == GOAL_STATE:
        return SearchResult([start_state], 0, 0, 0, 0.0)

    open_heap = []
    node_counter = 0
    g_cost = {start_state_tuple: 0}
    parent_map: Dict[tuple, Optional[tuple]] = {start_state_tuple: None}
    heapq.heappush(open_heap, (heuristic(start_state) + 0, 0, node_counter, start_state_tuple))
    node_counter += 1


    closed = set()
    nodes_expanded = 0
    nodes_generated = 0

    while open_heap:
        f, g, _, current_state_tuple = heapq.heappop(open_heap)
        nodes_expanded += 1

        if max_expansions is not None and nodes_expanded > max_expansions:
            elapsed = time.perf_counter() - start_time
            return SearchResult(None, nodes_expanded, nodes_generated, None, elapsed)

        if current_state_tuple == tuple(GOAL_STATE):
            path = []
            node = current_state_tuple
            while node is not None:
                path.append(list(node))
                node = parent_map[node]
            path.reverse()
            elapsed = time.perf_counter() - start_time
            return SearchResult(path, nodes_expanded, nodes_generated, len(path)-1, elapsed)

        closed.add(current_state_tuple)

        current_state = list(current_state_tuple)
        for neighbor in get_neighbors(current_state):
            nodes_generated += 1
            neighbor_state_tuple = tuple(neighbor)
            tentative_g = g + 1
            if neighbor_state_tuple in closed:
                if tentative_g >= g_cost.get(neighbor_state_tuple, float('inf')):
                    continue

            if tentative_g < g_cost.get(neighbor_state_tuple, float('inf')):
                g_cost[neighbor_state_tuple] = tentative_g
                parent_map[neighbor_state_tuple] = current_state_tuple
                h_cost = heuristic(neighbor)
                heapq.heappush(open_heap, (tentative_g + h_cost, tentative_g, node_counter, neighbor_state_tuple))
                node_counter += 1

    elapsed = time.perf_counter() - start_time
    return SearchResult(None, nodes_expanded, nodes_generated, None, elapsed)


# Run experiments comparing heuristics
def experiment(n_runs: int = 100,
               heuristics: Optional[List[Tuple[str, Callable[[List[int]], int]]]]= None,
               seed: Optional[int] = None,
               verbose: bool = True) -> Dict[str, Dict[str, float]]:

    if seed is not None:
        random.seed(seed)

    if heuristics is None:
        heuristics = [("hamming", hamming), ("manhattan", manhattan)]

    results = {name: {"nodes": [], "times": [], "costs": []} for name,_ in heuristics}

    for run_index in range(n_runs):
        start = generate_random_state()
        if verbose and (run_index % max(1, n_runs // 10) == 0):
            print(f"Run {run_index+1}/{n_runs}...")

        for name, h_function in heuristics:
            result = a_star(start, h_function)
            results[name]["nodes"].append(result.nodes_expanded)
            results[name]["times"].append(result.time_elapsed)
            results[name]["costs"].append(result.cost if result.cost is not None else float('nan'))


# Compute statistics
    stats = {}
    for name in results:
        nodes = results[name]["nodes"]
        times = results[name]["times"]
        costs = [c for c in results[name]["costs"] if not (c is None or (isinstance(c, float) and c != c))]
        stats[name] = {
        "mean_nodes_expanded": statistics.mean(nodes),
        "std_nodes_expanded": statistics.pstdev(nodes),  # population std dev
        "mean_time_sec": statistics.mean(times),
        "std_time_sec": statistics.pstdev(times),
        "mean_cost_moves": statistics.mean(costs) if costs else float('nan'),
        "std_cost_moves": statistics.pstdev(costs) if costs else float('nan'),
        "runs": n_runs
        }

    if verbose:
        print("\nExperiment summary:")
        for name, summary in stats.items():
            print(f" Heuristic: {name}")
            print(f"  Runs: {summary['runs']}")
            print(f"  Mean nodes expanded: {summary['mean_nodes_expanded']:.2f} ± {summary['std_nodes_expanded']:.2f}")
            print(f"  Mean time (s): {summary['mean_time_sec']:.6f} ± {summary['std_time_sec']:.6f}")
            print(f"  Mean solution cost (moves): {summary['mean_cost_moves']:.2f} ± {summary['std_cost_moves']:.2f}")
            print()
    return stats


# Run the experiment
if __name__ == "__main__":
    # Default: 100 runs, verbose
    stats = experiment(n_runs=100, seed=None, verbose=True)












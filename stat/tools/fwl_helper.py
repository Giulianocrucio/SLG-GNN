"""Helpers for folklore Weisfeiler--Leman isomorphism tests."""

import numpy as np
import time
import itertools

# ==========================================
# FAST-FAIL & EARLY EXIT CASCADE HELPERS
# ==========================================

def _check_fast_fails(adj1, adj2):
    """Fast heuristic checks: nodes, edges, degree sequence."""
    N = adj1.shape[0]
    if N != adj2.shape[0]:
        return False
    if N == 0:
        return True
    
    # Check total edges
    if np.sum(adj1) != np.sum(adj2):
        return False
    
    # Check degree sequences
    deg1 = np.sort(np.sum(adj1, axis=1))
    deg2 = np.sort(np.sum(adj2, axis=1))
    if not np.array_equal(deg1, deg2):
        return False
        
    return True

def _wl_1(adj1, adj2):
    """Standard 1-WL (Color Refinement) for extremely fast early dropout."""
    N = adj1.shape[0]
    
    # Initial colors are node degrees
    c1 = np.sum(adj1, axis=1).astype(int).tolist()
    c2 = np.sum(adj2, axis=1).astype(int).tolist()

    if sorted(c1) != sorted(c2):
        return False

    # Precompute adjacency lists for speed
    adj1_list = [np.where(adj1[i] > 0)[0].tolist() for i in range(N)]
    adj2_list = [np.where(adj2[i] > 0)[0].tolist() for i in range(N)]

    for _ in range(N):
        color_map = {}
        new_c1, new_c2 = [], []

        for i in range(N):
            sig = (c1[i], tuple(sorted([c1[j] for j in adj1_list[i]])))
            if sig not in color_map:
                color_map[sig] = len(color_map)
            new_c1.append(color_map[sig])

        for i in range(N):
            sig = (c2[i], tuple(sorted([c2[j] for j in adj2_list[i]])))
            if sig not in color_map:
                color_map[sig] = len(color_map)
            new_c2.append(color_map[sig])

        if sorted(new_c1) != sorted(new_c2):
            return False

        # If colors stabilize, 1-WL has converged
        if len(set(new_c1)) == len(set(c1)) and len(set(new_c2)) == len(set(c2)):
            break
            
        c1, c2 = new_c1, new_c2

    return True


def test_1wl_networkx(graph1, graph2):
    """Compare two NetworkX graphs with exact 1-WL until stabilization.

    Unlike a dense adjacency-matrix implementation, this keeps memory linear
    in the graph representation, which is important for explicit L2 graphs.
    The returned boolean is True when 1-WL does not distinguish the graphs.
    """
    start_time = time.perf_counter()
    try:
        if graph1.number_of_nodes() != graph2.number_of_nodes():
            return False, time.perf_counter() - start_time, False
        if graph1.number_of_edges() != graph2.number_of_edges():
            return False, time.perf_counter() - start_time, False

        nodes1 = list(graph1.nodes())
        nodes2 = list(graph2.nodes())
        colors1 = {node: graph1.degree[node] for node in nodes1}
        colors2 = {node: graph2.degree[node] for node in nodes2}

        if sorted(colors1.values()) != sorted(colors2.values()):
            return False, time.perf_counter() - start_time, False

        while True:
            color_map = {}
            new_colors1 = {}
            new_colors2 = {}

            for graph, colors, new_colors, nodes in (
                (graph1, colors1, new_colors1, nodes1),
                (graph2, colors2, new_colors2, nodes2),
            ):
                for node in nodes:
                    signature = (
                        colors[node],
                        tuple(sorted(colors[neighbor] for neighbor in graph[node])),
                    )
                    if signature not in color_map:
                        color_map[signature] = len(color_map)
                    new_colors[node] = color_map[signature]

            if sorted(new_colors1.values()) != sorted(new_colors2.values()):
                return False, time.perf_counter() - start_time, False

            previous_color_count = len(
                set(colors1.values()) | set(colors2.values())
            )
            new_color_count = len(
                set(new_colors1.values()) | set(new_colors2.values())
            )
            if new_color_count == previous_color_count:
                return True, time.perf_counter() - start_time, False

            colors1, colors2 = new_colors1, new_colors2
    except MemoryError:
        return None, time.perf_counter() - start_time, True

# ==========================================
# CORE FWL ALGORITHMS
# ==========================================

def _fwl_2(adj1, adj2):
    """Core logic for 2-FWL using dictionary hashing."""
    N = adj1.shape[0]
    tuples2 = list(itertools.product(range(N), repeat=2))
    
    # Initialize colors for 2-tuples (self-loop, adjacent, non-adjacent)
    c1, c2 = {}, {}
    for u, v in tuples2:
        c1[(u, v)] = 1 if u == v else (2 if adj1[u, v] > 0 else 3)
        c2[(u, v)] = 1 if u == v else (2 if adj2[u, v] > 0 else 3)
        
    if sorted(c1.values()) != sorted(c2.values()):
        return False

    while True:
        new_c1, new_c2 = {}, {}
        color_map = {}

        for c, new_c in [(c1, new_c1), (c2, new_c2)]:
            for u, v in tuples2:
                # 2-FWL multiset: iterate over all w
                mset = tuple(sorted((c[(u, w)], c[(w, v)]) for w in range(N)))
                sig = (c[(u, v)], mset)
                
                if sig not in color_map:
                    color_map[sig] = len(color_map)
                new_c[(u, v)] = color_map[sig]

        if sorted(new_c1.values()) != sorted(new_c2.values()):
            return False

        if len(set(new_c1.values())) == len(set(c1.values())):
            return True

        c1, c2 = new_c1, new_c2

def _fwl_3(adj1, adj2):
    """Core logic for 3-FWL using dictionary hashing."""
    N = adj1.shape[0]
    tuples3 = list(itertools.product(range(N), repeat=3))
    
    c1_init, c2_init = {}, {}
    
    # Initialize colors based on structural triplet states
    for u, v, w in tuples3:
        eqs = (u == v, v == w, u == w)
        edges1 = (adj1[u, v] > 0, adj1[v, w] > 0, adj1[u, w] > 0)
        edges2 = (adj2[u, v] > 0, adj2[v, w] > 0, adj2[u, w] > 0)
        c1_init[(u, v, w)] = (eqs, edges1)
        c2_init[(u, v, w)] = (eqs, edges2)
        
    # Canonicalize initial triplet signatures into integers
    c1, c2 = {}, {}
    color_map = {}
    for G_init, G_c in [(c1_init, c1), (c2_init, c2)]:
        for t in tuples3:
            sig = G_init[t]
            if sig not in color_map:
                color_map[sig] = len(color_map)
            G_c[t] = color_map[sig]

    if sorted(c1.values()) != sorted(c2.values()):
        return False

    while True:
        new_c1, new_c2 = {}, {}
        color_map = {}

        for c, new_c in [(c1, new_c1), (c2, new_c2)]:
            for u, v, w in tuples3:
                # 3-FWL multiset: iterate over all x
                mset = tuple(sorted((c[(x, v, w)], c[(u, x, w)], c[(u, v, x)]) for x in range(N)))
                sig = (c[(u, v, w)], mset)
                
                if sig not in color_map:
                    color_map[sig] = len(color_map)
                new_c[(u, v, w)] = color_map[sig]

        if sorted(new_c1.values()) != sorted(new_c2.values()):
            return False

        if len(set(new_c1.values())) == len(set(c1.values())):
            return True

        c1, c2 = new_c1, new_c2

# ==========================================
# PUBLIC WRAPPER FUNCTIONS (RETROCOMPATIBLE)
# ==========================================

def run_2_fwl(adj1, adj2):
    """
    2-FWL (Strictly equivalent to 3-WL).
    Uses dictionary multiset tracking and an early-exit cascade.
    """
    start_time = time.perf_counter()
    
    # Early Exit 1: Trivial invariants
    if not _check_fast_fails(adj1, adj2):
        return False, time.perf_counter() - start_time
        
    # Early Exit 2: 1-WL (Super fast, catches 99% of non-isomorphic graphs)
    if not _wl_1(adj1, adj2):
        return False, time.perf_counter() - start_time
        
    # Final exact check
    match = _fwl_2(adj1, adj2)
    return match, time.perf_counter() - start_time

def run_3_fwl(adj1, adj2):
    """
    3-FWL (Strictly equivalent to 4-WL).
    Cascades through fast-fails, 1-WL, and 2-FWL before running exact 3-FWL.
    """
    start_time = time.perf_counter()
    
    # Early Exit 1: Trivial invariants
    if not _check_fast_fails(adj1, adj2):
        return False, time.perf_counter() - start_time
        
    # Early Exit 2: 1-WL
    if not _wl_1(adj1, adj2):
        return False, time.perf_counter() - start_time
        
    # Early Exit 3: 2-FWL (If 2-FWL distinguishes them, 3-FWL will too)
    if not _fwl_2(adj1, adj2):
        return False, time.perf_counter() - start_time
        
    # Final exact check
    match = _fwl_3(adj1, adj2)
    return match, time.perf_counter() - start_time

def run_1_wl(adj1, adj2):
    """
    1-WL (Color Refinement).
    """
    start_time = time.perf_counter()
    
    if not _check_fast_fails(adj1, adj2):
        return False, time.perf_counter() - start_time
        
    match = _wl_1(adj1, adj2)
    return match, time.perf_counter() - start_time

def test_fwl_isomorphism(adj1, adj2, k=3):
    """
    Wrapper to test if two graphs are distinguished by k-WL/FWL equivalent.
    """
    if k == 2:
        match, t = run_1_wl(adj1, adj2)
    elif k == 3:
        match, t = run_2_fwl(adj1, adj2)
    elif k == 4:
        match, t = run_3_fwl(adj1, adj2)
    else:
        raise ValueError("Only k=2, k=3 and k=4 are supported.")
        
    return match, t, False

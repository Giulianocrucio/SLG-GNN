import collections
import torch
from torch_geometric.transforms import BaseTransform

# Ensure SLG2Data is available
from graphgym.contrib.transform.slg2_transform import SLG2Data

class L2PrunedTransform(BaseTransform):
    def __init__(self, K=2):
        self.K = K

    def __call__(self, data):
        return self.forward(data)

    def forward(self, data):
        # 1. Get undirected edges
        u, v = data.edge_index
        undirected_edge_mask = u < v
        unique_edges_tensor = data.edge_index[:, undirected_edge_mask]
        unique_edges = unique_edges_tensor.t().tolist() # list of [u, v]
        num_edges = len(unique_edges)
        
        # Build adjacency list for vertices
        # We need a fast way to get edges incident to a vertex
        adj = [[] for _ in range(data.num_nodes)]
        for e_id, (node_u, node_v) in enumerate(unique_edges):
            adj[node_u].append((node_v, e_id))
            adj[node_v].append((node_u, e_id))
            
        def get_incident_edges(e_id):
            node_u, node_v = unique_edges[e_id]
            inc = []
            # FIX 1: Check edge IDs instead of vertex IDs to safely support multigraphs
            for _, nbr_e_id in adj[node_u]:
                if nbr_e_id != e_id:
                    inc.append(nbr_e_id)
            for _, nbr_e_id in adj[node_v]:
                if nbr_e_id != e_id:
                    inc.append(nbr_e_id)
            return list(set(inc))

        # We need BFS up to distance K-1
        ValidPartners = [[] for _ in range(num_edges)]
        V_L2_star = []
        pruned_node_map = {}
        
        seen_for_current_e_i = [False] * num_edges
        
        for e_i in range(num_edges):
            node_u, node_v = unique_edges[e_i]
            
            # BFS 
            queue = collections.deque([(node_u, 0), (node_v, 0)])
            visited_vertices = {node_u: 0, node_v: 0}
            
            while queue:
                curr_node, dist = queue.popleft()
                if dist < self.K - 1:
                    for nbr, _ in adj[curr_node]:
                        if nbr not in visited_vertices:
                            visited_vertices[nbr] = dist + 1
                            queue.append((nbr, dist + 1))
                            
            local_added_edges = []
            for x, dist in visited_vertices.items():
                if dist < self.K:
                    for y, e_j in adj[x]:
                        if e_i == e_j or seen_for_current_e_i[e_j]:
                            continue
                            
                        seen_for_current_e_i[e_j] = True
                        local_added_edges.append(e_j)
                        
                        if e_i < e_j:
                            ValidPartners[e_i].append(e_j)
                            ValidPartners[e_j].append(e_i)
                            
                            node_id = len(V_L2_star)
                            V_L2_star.append((e_i, e_j))
                            pruned_node_map[(e_i, e_j)] = node_id
                            
            for e_j in local_added_edges:
                seen_for_current_e_i[e_j] = False
                
        num_pruned_nodes = len(V_L2_star)
        L2_star_Adj = [[] for _ in range(num_pruned_nodes)]
        visited = [False] * num_pruned_nodes
        
        for A_ID, (e_i, e_j) in enumerate(V_L2_star):
            added_neighbors = []
            
            inc_i = get_incident_edges(e_i)
            inc_j = get_incident_edges(e_j)
            I_A = set(inc_i).union(set(inc_j))
            
            for e_k in I_A:
                for e_l in ValidPartners[e_k]:
                    if e_l == e_k:
                        continue
                        
                    e_min, e_max = min(e_k, e_l), max(e_k, e_l)
                    if (e_min, e_max) not in pruned_node_map:
                        continue
                        
                    B_ID = pruned_node_map[(e_min, e_max)]
                    
                    if B_ID > A_ID and not visited[B_ID]:
                        visited[B_ID] = True
                        added_neighbors.append(B_ID)
                        
                        L2_star_Adj[A_ID].append(B_ID)
                        # FIX 2: Removed L2_star_Adj[B_ID].append(A_ID). 
                        # We only create a directed link here because we will use 
                        # .flip([0]) and concatenate later to make it undirected.
                        
            for B_ID in added_neighbors:
                visited[B_ID] = False
                
        if len(V_L2_star) > 0:
            l2_node_mapping = torch.tensor(V_L2_star, dtype=torch.long).t() # Shape [2, num_l2_nodes]
        else:
            l2_node_mapping = torch.empty((2, 0), dtype=torch.long)
            
        l2_edges_src = []
        l2_edges_dst = []
        for u in range(num_pruned_nodes):
            for v in L2_star_Adj[u]:
                l2_edges_src.append(u)
                l2_edges_dst.append(v)
        
        if len(l2_edges_src) > 0:
            l2_edge_index = torch.tensor([l2_edges_src, l2_edges_dst], dtype=torch.long)
        else:
            l2_edge_index = torch.empty((2, 0), dtype=torch.long)
            
        # Make the edges undirected for PyG message passing
        if l2_edge_index.size(1) > 0:
            l2_edge_index = torch.cat([l2_edge_index, l2_edge_index.flip([0])], dim=1)
            
        slg2_data = SLG2Data()
        
        for key, item in data:
            slg2_data[key] = item
            
        slg2_data.l2_node_mapping = l2_node_mapping
        slg2_data.l2_edge_index = l2_edge_index
        slg2_data.undirected_edge_mask = undirected_edge_mask
        
        return slg2_data
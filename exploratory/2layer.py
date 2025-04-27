import numpy as np
import networkx as nx
import random
import copy

def generate_ba_network(n, m=10, similarity=0.25):
    G1 = nx.barabasi_albert_graph(n, m, seed=42)

    G2 = copy.deepcopy(G1)

    total_edges = G1.number_of_edges()
    num_edges_to_overlap = int(similarity * total_edges)

    edges_G1 = list(G1.edges())
    random.shuffle(edges_G1)

    overlap_edges = set(edges_G1[:num_edges_to_overlap])
    edges_to_remove = set(G2.edges()) - overlap_edges

    for u, v in edges_to_remove:
        G2.remove_edge(u, v)

    nodes = list(G2.nodes())
    attempts = 0
    while G2.number_of_edges() < total_edges and attempts < 50000:
        u, v = random.sample(nodes, 2)
        if not G2.has_edge(u, v) and (u, v) not in edges_G1[num_edges_to_overlap:] and (v, u) not in edges_G1[num_edges_to_overlap:]:
            G2.add_edge(u, v)
        else:
            attempts += 1
    
    adj1 = nx.to_numpy_array(G1, dtype=int)
    adj2 = nx.to_numpy_array(G2, dtype=int)

    return G1, G2, adj1, adj2

def precompute_metrics(G1, G2, adj1, adj2, n):

    cc_dict1 = nx.clustering(G1)
    cc_dict2 = nx.clustering(G2)
    
    deg_dict1 = dict(G1.degree())
    deg_dict2 = dict(G2.degree())
    
  
    neighbors1_dict = {i: set(np.where(adj1[i] == 1)[0]) for i in range(n)}
    neighbors2_dict = {i: set(np.where(adj2[i] == 1)[0]) for i in range(n)}
    
    return cc_dict1, cc_dict2, deg_dict1, deg_dict2, neighbors1_dict, neighbors2_dict

def compute_matching_degree_matrix(n, adj1, adj2, matched_pairs, cc_dict1, cc_dict2, deg_dict1, deg_dict2, neighbors1_dict, neighbors2_dict):

    score_matrix = np.zeros((n, n))
    matched_dict1 = {i: j for i, j in matched_pairs}
    matched_dict2 = {j: i for i, j in matched_pairs}

    for i in range(n):
        if i in matched_dict1:
            continue  
        for j in range(n):
            if j in matched_dict2:
                continue  
            
            neighbors1 = neighbors1_dict[i]
            neighbors2 = neighbors2_dict[j]
            
          
            cmn_pairs = [(n1, matched_dict1[n1]) for n1 in neighbors1 
                        if n1 in matched_dict1 and matched_dict1[n1] in neighbors2]
            
            score = 0
            for n1, n2 in cmn_pairs:
                degree_term = (1 / np.log(deg_dict1[n1] + 1)) + (1 / np.log(deg_dict2[n2] + 1))
             
                clustering_term = cc_dict1[n1] + cc_dict2[n2]

                score += degree_term + clustering_term
                
            score_matrix[i, j] = score

    return score_matrix

def update_scores_for_neighbors(n1, n2, score_matrix, adj1, adj2, cc_dict1, cc_dict2, deg_dict1, deg_dict2, neighbors1_dict, neighbors2_dict, matched_pairs):

    matched_dict1 = {i: j for i, j in matched_pairs}
    matched_dict2 = {j: i for i, j in matched_pairs}
    
    neighbors_n1 = neighbors1_dict[n1] - set(matched_dict1.keys())
    neighbors_n2 = neighbors2_dict[n2] - set(matched_dict2.keys())

    for i in neighbors_n1:
        if i in matched_dict1:
            continue
        for j in neighbors_n2:
            if j in matched_dict2:
                continue
            degree_term = (1 / np.log(deg_dict1[n1] + 1)) + (1 / np.log(deg_dict2[n2] + 1))
            clustering_term = cc_dict1[n1] + cc_dict2[n2]
            score_matrix[i, j] += degree_term + clustering_term

def amd_algorithm(G1, G2, adj1, adj2, n, m, initial_matches, test_links):
    cc_dict1, cc_dict2, deg_dict1, deg_dict2, neighbors1_dict, neighbors2_dict = precompute_metrics(G1, G2, adj1, adj2, n)
    
 
    unmatched1 = set(range(n)) - {i for i, _ in initial_matches}
    unmatched2 = set(range(n)) - {j for _, j in initial_matches}
    matched_pairs = set(initial_matches)
    predicted_pairs = set()
    
    score_matrix = compute_matching_degree_matrix(n, adj1, adj2, matched_pairs, cc_dict1, cc_dict2, deg_dict1, deg_dict2, neighbors1_dict, neighbors2_dict)
    
    for i, j in initial_matches:
        score_matrix[i, j] = 0
    
    while unmatched1 and unmatched2:
        max_score = np.max(score_matrix)
        if max_score <= 0:
            break
            
        max_indices = np.where(score_matrix == max_score)
        best_pairs = list(zip(max_indices[0], max_indices[1]))
        
        for n1, n2 in best_pairs:
            if n1 in unmatched1 and n2 in unmatched2:
          
                matched_pairs.add((n1, n2))
                predicted_pairs.add((n1, n2))
                
    
                unmatched1.remove(n1)
                unmatched2.remove(n2)
                
                score_matrix[n1, :] = 0
                score_matrix[:, n2] = 0
                
                update_scores_for_neighbors(n1, n2, score_matrix, adj1, adj2, cc_dict1, cc_dict2, deg_dict1, deg_dict2, neighbors1_dict, neighbors2_dict, matched_pairs)
    
    true_positives = len(predicted_pairs & test_links)
    recall = true_positives / len(test_links) if test_links else 0
    precision = true_positives / len(predicted_pairs) if predicted_pairs else 0
    
    return recall, precision

def main():
    n_values = [2000,4000,6000,8000,10000]
    p_values = [0.02, 0.04, 0.06, 0.08, 0.10]
    m = 10
    results = {}

    for n in n_values:
        
        G1, G2, adj1, adj2 = generate_ba_network(n, m)
        true_links = set((i, i) for i in range(n))
        available_links = list(true_links)
        initial_matches = set()
        print(f"\n--- Experiments for Network Size: {n} ---", flush=True)

        for p in p_values:
            num_new_links = int(0.02 * n)
            if len(available_links) < num_new_links:
                num_new_links = len(available_links)
            new_links = set(random.sample(available_links, num_new_links))
            available_links = [link for link in available_links if link not in new_links]
            initial_matches.update(new_links)
            test_links = true_links - initial_matches

      
            recall, precision = amd_algorithm(G1, G2, adj1, adj2, n, m, initial_matches.copy(), test_links.copy())
            results[(n, p)] = (recall, precision)
            print(f"p={p:.2f}: Recall={recall:.4f}, Precision={precision:.4f}", flush=True)

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    main()
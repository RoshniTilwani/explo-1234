import numpy as np
import networkx as nx
import random
from concurrent.futures import ProcessPoolExecutor
from tabulate import tabulate
import os

def load_london_multiplex(edge_file, node_file):
    if not os.path.exists(node_file):
        raise FileNotFoundError(f"Node file {node_file} not found. Ensure it exists in {os.path.dirname(node_file)}.")
    if not os.path.exists(edge_file):
        raise FileNotFoundError(f"Edge file {edge_file} not found. Ensure it exists in {os.path.dirname(edge_file)}.")

    nodes = set()
    with open(node_file, "r") as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split()
            node_id = int(parts[0])
            nodes.add(node_id)

    G1, G2, G3 = nx.Graph(), nx.Graph(), nx.Graph()
    G1.add_nodes_from(nodes)
    G2.add_nodes_from(nodes)
    G3.add_nodes_from(nodes)

    with open(edge_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            layer, node1, node2, weight = int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])
            if layer == 1:
                G1.add_edge(node1, node2, weight=weight)
            elif layer == 2:
                G2.add_edge(node1, node2, weight=weight)
            elif layer == 3:
                G3.add_edge(node1, node2, weight=weight)

    return G1, G2, G3
#for neighbour of unmatched nodes
def build_inverted_index(neighbors_dict, unmatched):
    inverted = {}
    for node in unmatched:
        for neighbor in neighbors_dict[node]:
            if neighbor not in inverted:
                inverted[neighbor] = set()
            inverted[neighbor].add(node)
    return inverted

def precompute_metrics(G1, G2, G3, centrality_type):
    clustering1 = nx.clustering(G1)
    clustering2 = nx.clustering(G2)
    clustering3 = nx.clustering(G3)

    if centrality_type == 'degree':
        centrality1 = {node: G1.degree(node) for node in G1.nodes()}
        centrality2 = {node: G2.degree(node) for node in G2.nodes()}
        centrality3 = {node: G3.degree(node) for node in G3.nodes()}
    elif centrality_type == 'eigenvector':
        try:
            centrality1 = nx.eigenvector_centrality(G1, max_iter=1000, tol=1e-06)
            centrality2 = nx.eigenvector_centrality(G2, max_iter=1000, tol=1e-06)
            centrality3 = nx.eigenvector_centrality(G3, max_iter=1000, tol=1e-06)
        except nx.PowerIterationFailedConvergence:
            print(f"Warning: Eigenvector centrality failed for {centrality_type}. Using degree centrality.")
            centrality1 = {node: G1.degree(node) for node in G1.nodes()}
            centrality2 = {node: G2.degree(node) for node in G2.nodes()}
            centrality3 = {node: G3.degree(node) for node in G3.nodes()}
    elif centrality_type == 'pagerank':
        centrality1 = nx.pagerank(G1, alpha=0.85)
        centrality2 = nx.pagerank(G2, alpha=0.85)
        centrality3 = nx.pagerank(G3, alpha=0.85)
    elif centrality_type == 'katz':
        try:
            centrality1 = nx.katz_centrality(G1, alpha=0.1, beta=1.0, max_iter=1000, tol=1e-06)
            centrality2 = nx.katz_centrality(G2, alpha=0.1, beta=1.0, max_iter=1000, tol=1e-06)
            centrality3 = nx.katz_centrality(G3, alpha=0.1, beta=1.0, max_iter=1000, tol=1e-06)
        except nx.PowerIterationFailedConvergence:
            print(f"Warning: Katz centrality failed for {centrality_type}. Using degree centrality.")
            centrality1 = {node: G1.degree(node) for node in G1.nodes()}
            centrality2 = {node: G2.degree(node) for node in G2.nodes()}
            centrality3 = {node: G3.degree(node) for node in G3.nodes()}

    return clustering1, clustering2, clustering3, centrality1, centrality2, centrality3

def compute_matching_degree(adj1, adj2, node1, node2, G1, G2, matched_pairs, clustering1, clustering2, centrality1, centrality2, centrality_type):
    matched_dict1 = {i: j for i, j in matched_pairs}
    neighbors1 = set(np.where(adj1[node1] > 0)[0])
    neighbors2 = set(np.where(adj2[node2] > 0)[0])

    cmn_pairs = []
    for n1 in neighbors1:
        if n1 in matched_dict1:
            n2 = matched_dict1[n1]
            if n2 in neighbors2:
                cmn_pairs.append((n1, n2))

    score = 0
    for n1, n2 in cmn_pairs:
        cent_n1 = centrality1[n1]
        cent_n2 = centrality2[n2]
        centrality_term = (1 / np.log(cent_n1 + 1)) + (1 / np.log(cent_n2 + 1))

        cc_n1 = clustering1[n1]
        cc_n2 = clustering2[n2]
        clustering_term = cc_n1 + cc_n2

        score += centrality_term + clustering_term

    return score

def compute_matching_degree_dict(adj1, adj2, G1, G2, matched_pairs, clustering1, clustering2, centrality1, centrality2, unmatched1, unmatched2, centrality_type):
    score_dict = {}
    neighbors1_dict = {i: set(np.where(adj1[i] > 0)[0]) for i in unmatched1}
    neighbors2_dict = {i: set(np.where(adj2[i] > 0)[0]) for i in unmatched2}
    inv_index1 = build_inverted_index(neighbors1_dict, unmatched1)
    inv_index2 = build_inverted_index(neighbors2_dict, unmatched2)

    for m1, m2 in matched_pairs:
        candidates1 = inv_index1.get(m1, set()) & unmatched1
        candidates2 = inv_index2.get(m2, set()) & unmatched2
        for n1 in candidates1:
            for n2 in candidates2:
                score = compute_matching_degree(adj1, adj2, n1, n2, G1, G2, matched_pairs, clustering1, clustering2, centrality1, centrality2, centrality_type)
                if score > 0:
                    score_dict[(n1, n2)] = score

    return score_dict

def update_scores_for_neighbors(n1, n2, score_dict, adj1, adj2, G1, G2, clustering1, clustering2, centrality1, centrality2, unmatched1, unmatched2, centrality_type):
    neighbors1 = set(np.where(adj1[n1] > 0)[0]) & unmatched1
    neighbors2 = set(np.where(adj2[n2] > 0)[0]) & unmatched2

    for i in neighbors1:
        for j in neighbors2:
            score = compute_matching_degree(adj1, adj2, i, j, G1, G2, {(n1, n2)}, clustering1, clustering2, centrality1, centrality2, centrality_type)
            if score > 0:
                score_dict[(i, j)] = score_dict.get((i, j), 0) + score

def clean_score_dict(score_dict, unmatched1, unmatched2):
    return {(n1, n2): score for (n1, n2), score in score_dict.items() if n1 in unmatched1 and n2 in unmatched2}

def amd_algorithm(G1, G2, G3, train_links12, train_links23, train_links13, common_nodes, centrality_type):
    clustering1, clustering2, clustering3, centrality1, centrality2, centrality3 = precompute_metrics(G1, G2, G3, centrality_type)

    adj1 = nx.to_numpy_array(G1, nodelist=sorted(common_nodes), dtype=int)
    adj2 = nx.to_numpy_array(G2, nodelist=sorted(common_nodes), dtype=int)
    adj3 = nx.to_numpy_array(G3, nodelist=sorted(common_nodes), dtype=int)

    all_links12 = {(s, s) for s in common_nodes}
    all_links23 = {(s, s) for s in common_nodes}
    all_links13 = {(s, s) for s in common_nodes}

    test_links12 = all_links12 - train_links12
    test_links23 = all_links23 - train_links23
    test_links13 = all_links13 - train_links13

    unmatched1in12 = set(common_nodes) - {i for i, _ in train_links12}
    unmatched2in12 = set(common_nodes) - {j for _, j in train_links12}
    unmatched2in23 = set(common_nodes) - {i for i, _ in train_links23}
    unmatched3in23 = set(common_nodes) - {j for _, j in train_links23}
    unmatched1in13 = set(common_nodes) - {i for i, _ in train_links13}
    unmatched3in13 = set(common_nodes) - {j for _, j in train_links13}

    predicted_links12 = set()
    predicted_links23 = set()
    predicted_links13 = set()

    score_dict12 = compute_matching_degree_dict(adj1, adj2, G1, G2, train_links12, clustering1, clustering2, centrality1, centrality2, unmatched1in12, unmatched2in12, centrality_type)
    score_dict23 = compute_matching_degree_dict(adj2, adj3, G2, G3, train_links23, clustering2, clustering3, centrality2, centrality3, unmatched2in23, unmatched3in23, centrality_type)
    score_dict13 = compute_matching_degree_dict(adj1, adj3, G1, G3, train_links13, clustering1, clustering3, centrality1, centrality3, unmatched1in13, unmatched3in13, centrality_type)

    while unmatched1in12 or unmatched2in23 or unmatched1in13:
        score_dict12 = clean_score_dict(score_dict12, unmatched1in12, unmatched2in12)
        score_dict23 = clean_score_dict(score_dict23, unmatched2in23, unmatched3in23)
        score_dict13 = clean_score_dict(score_dict13, unmatched1in13, unmatched3in13)

        best_score12 = -float('inf')
        best_score23 = -float('inf')
        best_score13 = -float('inf')
        best_pairs12 = []
        best_pairs23 = []
        best_pairs13 = []

        for (n1, n2), score in score_dict12.items():
            if score > best_score12:
                best_score12 = score
                best_pairs12 = [(n1, n2)]
            elif score == best_score12:
                best_pairs12.append((n1, n2))

        for (n2, n3), score in score_dict23.items():
            if score > best_score23:
                best_score23 = score
                best_pairs23 = [(n2, n3)]
            elif score == best_score23:
                best_pairs23.append((n2, n3))

        for (n1, n3), score in score_dict13.items():
            if score > best_score13:
                best_score13 = score
                best_pairs13 = [(n1, n3)]
            elif score == best_score13:
                best_pairs13.append((n1, n3))

        max_score = max(best_score12, best_score23, best_score13)
        if max_score <= 0:
            break

        if best_score12 == max_score and best_pairs12:
            for n1, n2 in best_pairs12:
                if n1 in unmatched1in12 and n2 in unmatched2in12:
                    predicted_links12.add((n1, n2))
                    train_links12.add((n1, n2))
                    unmatched1in12.remove(n1)
                    unmatched2in12.remove(n2)
                    update_scores_for_neighbors(n1, n2, score_dict12, adj1, adj2, G1, G2, clustering1, clustering2, centrality1, centrality2, unmatched1in12, unmatched2in12, centrality_type)

        if best_score23 == max_score and best_pairs23:
            for n2, n3 in best_pairs23:
                if n2 in unmatched2in23 and n3 in unmatched3in23:
                    predicted_links23.add((n2, n3))
                    train_links23.add((n2, n3))
                    unmatched2in23.remove(n2)
                    unmatched3in23.remove(n3)
                    update_scores_for_neighbors(n2, n3, score_dict23, adj2, adj3, G2, G3, clustering2, clustering3, centrality2, centrality3, unmatched2in23, unmatched3in23, centrality_type)

        if best_score13 == max_score and best_pairs13:
            for n1, n3 in best_pairs13:
                if n1 in unmatched1in13 and n3 in unmatched3in13:
                    predicted_links13.add((n1, n3))
                    train_links13.add((n1, n3))
                    unmatched1in13.remove(n1)
                    unmatched3in13.remove(n3)
                    update_scores_for_neighbors(n1, n3, score_dict13, adj1, adj3, G1, G3, clustering1, clustering3, centrality1, centrality3, unmatched1in13, unmatched3in13, centrality_type)

    true_positives = (len(predicted_links12 & test_links12) +
                      len(predicted_links23 & test_links23) +
                      len(predicted_links13 & test_links13))
    total_predicted = len(predicted_links12) + len(predicted_links23) + len(predicted_links13)
    total_true = len(test_links12) + len(test_links23) + len(test_links13)
    precision = true_positives / total_predicted if total_predicted > 0 else 0
    recall = true_positives / total_true if total_true > 0 else 0
    return precision, recall

def run_single_experiment(args):
    G1, G2, G3, n, p, ctype, initial_matches12, initial_matches23, initial_matches13, common_nodes = args
    precision, recall = amd_algorithm(G1, G2, G3, initial_matches12.copy(),
                                     initial_matches23.copy(), initial_matches13.copy(),
                                     common_nodes, ctype)
    return ctype, p, precision, recall

def run_experiments(G1, G2, G3):
    network_sizes = [369]
    p_values = [0.02, 0.04, 0.06, 0.08, 0.1]
    centrality_types = ['degree', 'eigenvector', 'pagerank', 'katz']
    overall_results = {}

    for n in network_sizes:
        print(f"\n--- Experiments for Network Size: {n} ---")
        np.random.seed(42)
        random.seed(42)

        common_nodes = list(G1.nodes())
        true_links12 = set((i, i) for i in common_nodes)
        true_links23 = set((i, i) for i in common_nodes)
        true_links13 = set((i, i) for i in common_nodes)

        available_links12 = list(true_links12)
        available_links23 = list(true_links23)
        available_links13 = list(true_links13)

        size_results = {ctype: {p: {"Precision": 0, "Recall": 0} for p in p_values} for ctype in centrality_types}

        experiment_args = []
        initial_matches12 = set()
        initial_matches23 = set()
        initial_matches13 = set()

        for p in p_values:
            num_new_links = int(0.02 * n)
            if len(available_links12) < num_new_links:
                num_new_links = len(available_links12)
            new_links12 = set(random.sample(available_links12, num_new_links))
            initial_matches12.update(new_links12)

            if len(available_links23) < num_new_links:
                num_new_links = len(available_links23)
            new_links23 = set(random.sample(available_links23, num_new_links))
            initial_matches23.update(new_links23)

            if len(available_links13) < num_new_links:
                num_new_links = len(available_links13)
            new_links13 = set(random.sample(available_links13, num_new_links))
            initial_matches13.update(new_links13)

            for ctype in centrality_types:
                experiment_args.append((G1, G2, G3, n, p, ctype, initial_matches12.copy(), initial_matches23.copy(), initial_matches13.copy(), common_nodes))

        results = [run_single_experiment(args) for args in experiment_args]

        for ctype, p, precision, recall in results:
            size_results[ctype][p] = {"Precision": precision, "Recall": recall}
            print(f"Centrality={ctype}, p={p:.2f}: Precision={precision:.4f}, Recall={recall:.4f}")

        overall_results[n] = size_results


    return overall_results

def main():
    edge_file = "london_transport_multiplex.edges"
    node_file = "london_transport_nodes.txt"

    try:
        G1, G2, G3 = load_london_multiplex(edge_file, node_file)
        results = run_experiments(G1, G2, G3)
        return results
    except Exception as e:
        print(f"Error in main: {e}")
        return None

if __name__ == "__main__":
    results = main()
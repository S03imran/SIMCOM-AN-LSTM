import os
import numpy as np
import datetime
import math
import networkx as nx
import multiprocessing as mp
import random
from functools import partial
import leidenalg
import time
import sys
import json


var_dict_main = {}


def local_path(adj, parameter=0.05):
    print("inside local path")
    G = nx.Graph(adj)
    adj2 = np.zeros(shape=(len(adj), len(adj)))
    for (u, v) in G.edges:
        adj2[u][v] = 1
        adj2[v][u] = 1
    common1 = np.matmul(adj2, adj2)
    common2 = np.matmul(common1, adj2) * parameter
    common = common1 + common2
    return common


def gen_rand_edges_pool_single(num, var_dict_main):
    G = var_dict_main['graph']
    seen = set()
    nodes = list(G.nodes)
    x, y = random.choice(nodes), random.choice(nodes)
    t = 0
    while t < num:
        if x != y and not G.has_edge(x, y) and (y, x) not in seen and (x, y) not in seen:
            seen.add((x, y))
            t += 1
        x, y = random.choice(nodes), random.choice(nodes)
    return seen


def gen_rand_edges(num, G, var_dict_main):
    num = num * 5
    print("generating random edges")
    cpu = max(1, mp.cpu_count() - 1)
    arglist = [int(num / cpu) for _ in range(cpu)]

    var_dict_main['graph'] = G

    seen = set()
    with mp.Pool(cpu) as p:
        element = p.map(partial(gen_rand_edges_pool_single, var_dict_main=var_dict_main), arglist)
        for e in element:
            seen.update(e)

    nodes = list(G.nodes)
    x, y = random.choice(nodes), random.choice(nodes)
    t = len(seen)
    while t < num:
        if x != y and not G.has_edge(x, y) and (y, x) not in seen and (x, y) not in seen:
            seen.add((x, y))
            t += 1
        x, y = random.choice(nodes), random.choice(nodes)
    return list(seen)


def data(m, t):
    print("reading dataset from file")
    with open('./datasets_dynamic/' + str(t) + ".txt", 'r') as f:
        edgelist = [list(map(int, q.split())) for q in f.read().split("\n")[:-1] if q.strip()]

    maxi = max(x[-1] for x in edgelist)
    mini = min(x[-1] for x in edgelist)
    w = int((maxi - mini) / m)
    edgelist.sort(key=lambda x: x[-1])

    arr = [mini + w * i for i in range(0, m + 1)]
    arri = []
    for i in range(0, m):
        temp = [
            [j[0], j[1]]
            for j in edgelist
            if arr[i] <= j[-1] <= arr[i + 1] and j[0] != j[1]
        ]
        if temp:
            arri.append(temp)

    print("after read")
    for item in arri:
        print(len(item))
    return arri


def gen_graph(l):
    print("inside gen graph")
    t_graph = []
    edgelist_new = []
    for i in l:
        graph = nx.Graph()
        graph.add_edges_from(i)
        graph.remove_edges_from(nx.selfloop_edges(graph))
        t_graph.append(graph)
        edgelist_new.append(list(graph.edges))
    return [t_graph, edgelist_new]


def partition_to_lp(x, y, graph, comm_list):
    count = 0
    comm_dict = dict()
    comm_no_indi = dict()
    for item in comm_list:
        count += 1
        comm_no_indi[count] = len(item)
        for node in item:
            comm_dict[node] = count

    # Safeguard for isolated/unlabelled nodes in sparse training splits
    if x not in comm_dict or y not in comm_dict:
        return 0.0

    reg_x = {x}
    reg_y = {y}
    for _ in range(3):
        temp_x = set(reg_x)
        for curr in reg_x:
            temp_x.update(graph.neighbors(curr))
        temp_y = set(reg_y)
        for curr in reg_y:
            temp_y.update(graph.neighbors(curr))
        reg_x = temp_x
        reg_y = temp_y

    reg_x.discard(x)
    reg_y.discard(y)
    common_reg = reg_x.intersection(reg_y)

    count_comm = {key: 0 for key in comm_no_indi.keys()}
    for item in common_reg:
        if item in comm_dict:
            count_comm[comm_dict[item]] += 1

    lp = 0.0
    for key in comm_no_indi.keys():
        if comm_dict[x] == comm_dict[y] == key:
            lp += count_comm[key]
        else:
            lp += count_comm[key] / comm_no_indi[key]
    return lp


def extract_pair_features(G, pairs):
    """
    Extract all 18 similarity + community features from the paper for a list of (u, v) pairs
    strictly from graph G (no test-edge leakage):
      Local (4):       CN, JC, AA, PA
      Global (4):      SP, ACT, MFI, COSP
      Quasi-local (4): LP, L3, CCLP, NLC
      Community (6):   DER, SURP, SBM, LEIDEN, EIGEN, CPM
    Returns: np.ndarray of shape (len(pairs), 18)
    """
    from cdlib.algorithms import (
        der, surprise_communities, sbm_dl_nested, leiden, eigenvector, cpm
    )
    from scipy.sparse.csgraph import laplacian

    nodes = list(G.nodes())
    dict_node = {node: idx for idx, node in enumerate(nodes)}
    adj = nx.to_numpy_array(G, nodelist=nodes)

    # Precompute clustering coefficients once
    clustering = nx.clustering(G)

    # 6 Community partitions from the paper
    comm_der = json.loads(der(G).to_json())['communities']
    comm_surp = json.loads(surprise_communities(G).to_json())['communities']
    comm_sbm = json.loads(sbm_dl_nested(G).to_json())['communities']
    comm_leiden = json.loads(leiden(G).to_json())['communities']
    comm_eigen = json.loads(eigenvector(G).to_json())['communities']
    comm_cpm = json.loads(cpm(G).to_json())['communities']

    # Global & quasi-local matrices
    L = laplacian(adj)
    try:
        L_pinverse = np.linalg.pinv(L)
    except Exception:
        L_pinverse = np.zeros_like(adj)

    inverse = np.linalg.inv(np.identity(len(adj)) + L)
    common_lp = local_path(adj)

    features = np.zeros((len(pairs), 18), dtype=np.float32)

    for idx, (u, v) in enumerate(pairs):
        if not (G.has_node(u) and G.has_node(v)):
            continue

        i = dict_node[u]
        j = dict_node[v]

        nbrs_u = set(G.neighbors(u))
        nbrs_v = set(G.neighbors(v))
        common_nbrs = nbrs_u.intersection(nbrs_v)
        union_len = len(nbrs_u.union(nbrs_v))

        # --- Local features (4) ---
        # 1. Common Neighbors (CN)
        cn_val = len(common_nbrs)
        # 2. Jaccard Coefficient (JC)
        jc_val = (cn_val / union_len) if union_len > 0 else 0.0
        # 3. Adamic-Adar (AA)
        aa_val = sum(1.0 / math.log(G.degree[w]) for w in common_nbrs if G.degree[w] > 1)
        # 4. Preferential Attachment (PA)
        pa_val = G.degree[u] * G.degree[v]

        # --- Global features (4) ---
        # 5. Shortest Path (SP)
        try:
            sp_val = nx.shortest_path_length(G, u, v)
        except nx.NetworkXNoPath:
            sp_val = 0.0
        # 6. Average Commute Time similarity (ACT)
        act_denom = L_pinverse[i, i] + L_pinverse[j, j] - 2.0 * L_pinverse[i, j]
        act_val = (1.0 / act_denom) if act_denom > 1e-12 else 0.0
        # 7. Matrix Forest Index (MFI)
        mfi_val = max(0.0, inverse[i, j])
        # 8. Cosine Similarity on Laplacian Pseudoinverse (COSP)
        denom_sq = L_pinverse[i, i] * L_pinverse[j, j]
        cosp_val = max(0.0, L_pinverse[i, j] / math.sqrt(denom_sq)) if denom_sq > 0 else 0.0

        # --- Quasi-local features (4) ---
        # 9. Local Path (LP)
        lp_val = common_lp[i, j]
        # 10. Path of Length 3 (L3)
        l3_val = 0.0
        for n1 in nbrs_u:
            for n2 in G.neighbors(n1):
                if G.has_edge(v, n2):
                    l3_val += 1.0 / math.sqrt(G.degree[n1] * G.degree[n2])
        # 11. Clustering Coefficient-based Link Prediction (CCLP)
        cclp_val = sum(clustering[w] for w in common_nbrs)
        # 12. Node and Link Clustering Coefficient (NLC)
        nlc_val = sum(
            clustering[w] / (G.degree[w] - 1.0)
            for w in common_nbrs
            if G.degree[w] > 1
        )

        # --- Community features (6) ---
        # 13-18. DER, SURP, SBM, LEIDEN, EIGEN, CPM
        der_val = partition_to_lp(u, v, G, comm_der)
        surp_val = partition_to_lp(u, v, G, comm_surp)
        sbm_val = partition_to_lp(u, v, G, comm_sbm)
        leiden_val = partition_to_lp(u, v, G, comm_leiden)
        eigen_val = partition_to_lp(u, v, G, comm_eigen)
        cpm_val = partition_to_lp(u, v, G, comm_cpm)

        features[idx] = [
            cn_val, jc_val, aa_val, pa_val,
            sp_val, act_val, mfi_val, cosp_val,
            lp_val, l3_val, cclp_val, nlc_val,
            der_val, surp_val, sbm_val, leiden_val, eigen_val, cpm_val
        ]

    return features


def features_comm_opti(m, t, f_no=18):
    identity = " algo - comm dyn dataset - " + str(t)

    data_curr = data(m, t)
    l = [list(set(tuple(sorted(sub)) for sub in i)) for i in data_curr]

    t_graph, l = gen_graph(l)

    teCt = list(l[m - 1])
    var_dict_main['graph'] = t_graph[m - 1]
    reCt = gen_rand_edges(len(teCt), t_graph[m - 1], var_dict_main)
    teCt.extend(reCt)
    teCt = list(set(tuple(sorted(sub)) for sub in teCt))

    list1 = []
    edges_dict = dict()
    for t1 in range(0, m - 1):
        G = t_graph[t1]
        feats = extract_pair_features(G, teCt)
        for idx, e in enumerate(teCt):
            edge_key = f"{e[0]}+{e[1]}"
            row = feats[idx].tolist()
            if t1 == m - 2:
                row.append(1 if t_graph[m - 1].has_edge(e[0], e[1]) else 0)
            if edge_key in edges_dict:
                edges_dict[edge_key].extend(row)
            else:
                edges_dict[edge_key] = row

    for e in teCt:
        edge_key = f"{e[0]}+{e[1]}"
        list1.append(edges_dict[edge_key])

    f = np.array(list1)
    np.take(f, np.random.permutation(f.shape[0]), axis=0, out=f)
    print("after get feature" + str(identity))
    print("shape of feature = " + str(f.shape))
    return f
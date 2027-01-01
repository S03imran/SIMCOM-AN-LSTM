import networkx as nx
import numpy as np
import pandas as pd
from keras_self_attention import SeqSelfAttention

from sklearn.metrics import (
    roc_auc_score, average_precision_score, recall_score,
    precision_score, f1_score, precision_recall_curve,
    accuracy_score, balanced_accuracy_score
)
from sklearn.preprocessing import MinMaxScaler

# -------------------------------------methods called-----------------------------------------------

from elp_all_link_pred_algo import (
    aa, ra, cclp, cclp2, cn, pa, jc, car,
    rooted_pagerank_linkpred, normalize, clp_id_main, elp, nlc
)
from comm_dyn import features_comm_opti, local_path, extract_pair_features

import time
import random
from xlwt import Workbook
import xlrd
import datetime
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, GlobalAveragePooling1D


if __name__ == '__main__':
    starttime_full = time.time()
    var_dict_main = {}

    def auprgraph_all(adj, file_name, algo):
        file_write_name = './result_all_elp/result_' + algo + '/' + file_name + ".txt"
        os.makedirs(os.path.dirname(file_write_name), exist_ok=True)
        starttime_aup = time.time()
        ratio = []
        aupr = []
        recall = []
        auc = []
        avg_prec = []
        acc_score = []
        bal_acc_score = []
        f1 = []
        prec = []
        G = nx.Graph(adj)
        G.remove_edges_from(nx.selfloop_edges(G))
        print("nodes - " + str(len(adj)) + " edges - " + str(G.number_of_edges()) + " name - " + str(file_name))
        for i in [0.7, 0.8, 0.9]:
            print("nodes - " + str(len(adj)) + " edges - " + str(G.number_of_edges()) + " name - " + str(file_name))
            print("For ratio : ", i - 1)
            if algo in ["cn", "aa", "jc", "pa", "cclp", "clp_id_main", "elp", "nlc", "cosp", "mfi", "l3", "act", "cclp2", "car", "lp"]:
                print("algo - " + algo)
                avg_array = avg_seq_all(G, file_name, i, algo)
            elif algo in ["feature_comm_opti"]:
                avg_array = avg_seq(G, file_name, i, algo)
            aupr.append(avg_array[0])
            auc.append(avg_array[1])
            avg_prec.append(avg_array[2])
            ratio.append(i - 1)

        print("Ratio:-", ratio)
        print("AUPR:-", aupr)
        print("AUC:-", auc)
        print("Avg Precision:-", avg_prec)
        endtime_aup = time.time()
        print('That aup took {} seconds'.format(endtime_aup - starttime_aup))

        wb = Workbook()
        sheet1 = wb.add_sheet('Sheet 1', cell_overwrite_ok=True)
        sheet1.write(0, 0, 'Ratio')
        sheet1.write(0, 1, 'AUPR')
        sheet1.write(0, 2, 'AUC')
        sheet1.write(0, 3, 'AVG PRECISION')
        for i in range(3):
            sheet1.write(3 - i, 0, ratio[i] * -1)
            sheet1.write(3 - i, 1, aupr[i])
            sheet1.write(3 - i, 2, auc[i])
            sheet1.write(3 - i, 3, avg_prec[i])

        wb.save('./result_all_elp/result_' + algo + '/' + file_name + ".xls")

        currentDT = datetime.datetime.now()
        print(str(currentDT))

        with open('./result_all_elp/current_all.txt', 'a') as file_all:
            text_final = (
                "full algo = " + algo + " file name = " + file_name + " time = " +
                str((endtime_aup - starttime_aup)) + " date_time = " + str(currentDT) + "\n"
            )
            file_all.write(text_final)
            print(text_final)

        return aupr, ratio, recall, auc, avg_prec, acc_score, bal_acc_score, f1, prec

    def avg_seq(g, file_name, ratio, algo):
        start_time_ratio = time.time()
        aupr = 0.0
        auc = 0.0
        avg_prec = 0.0
        loop = 50
        ratio = round(ratio, 1)
        graph_original = g
        print("avg sequential called for algo - " + str(algo) + " ratio - " + str(ratio))

        for single_iter in range(loop):
            starttime = time.time()
            adj_original = nx.adjacency_matrix(graph_original).todense()
            nodes = list(range(len(adj_original)))
            edges_original = list(graph_original.edges())
            random.shuffle(edges_original)

            # Identical train/test edge split to avg_seq_all
            num_train = int(ratio * len(edges_original))
            edges_train = edges_original[:num_train]

            graph_train = nx.Graph()
            graph_train.add_nodes_from(nodes)
            graph_train.add_edges_from(edges_train)

            graph_test = nx.Graph()
            graph_test.add_nodes_from(nodes)
            graph_test.add_edges_from(edges_original)
            graph_test.remove_edges_from(edges_train)

            # --- 1. Leak-free internal split of graph_train for LSTM supervision ---
            edges_train_shuffled = list(edges_train)
            random.shuffle(edges_train_shuffled)
            split_idx = int(0.8 * len(edges_train_shuffled))
            feat_train_edges = edges_train_shuffled[:split_idx]
            pos_train_pairs = edges_train_shuffled[split_idx:]

            graph_feat_train = nx.Graph()
            graph_feat_train.add_nodes_from(nodes)
            graph_feat_train.add_edges_from(feat_train_edges)

            # Sample negative training pairs strictly from non-edges of graph_train
            neg_train_pairs = []
            seen_neg = set()
            while len(neg_train_pairs) < len(pos_train_pairs):
                u = random.choice(nodes)
                v = random.choice(nodes)
                if u != v and not graph_train.has_edge(u, v) and (u, v) not in seen_neg:
                    seen_neg.add((u, v))
                    seen_neg.add((v, u))
                    neg_train_pairs.append((u, v))

            train_pairs = pos_train_pairs + neg_train_pairs
            y_train = np.array([1] * len(pos_train_pairs) + [0] * len(neg_train_pairs), dtype=np.float32)

            X_train_raw = extract_pair_features(graph_feat_train, train_pairs)

            # Fit scaler ONLY on training features
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train_raw)
            # Shape: (num_train_pairs, 18, 1) -> independent per-pair feature sequence
            X_train = X_train_scaled.reshape((X_train_scaled.shape[0], X_train_scaled.shape[1], 1))

            # Shuffle training samples
            perm = np.random.permutation(len(y_train))
            X_train, y_train = X_train[perm], y_train[perm]

            # --- 2. Train Attention-LSTM (matches Table 2: LSTM=32, Dense=32, Epochs=5, Batch=32) ---
            tf.keras.backend.clear_session()
            model = Sequential()
            model.add(LSTM(32, input_shape=(X_train.shape[1], 1), return_sequences=True))
            model.add(SeqSelfAttention(attention_activation='sigmoid'))
            model.add(GlobalAveragePooling1D())
            model.add(Dense(32, activation='relu'))
            model.add(Dense(1, activation='sigmoid'))
            model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
            model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

            # --- 3. Evaluate on the EXACT same candidate set as avg_seq_all ---
            eval_pairs = []
            array_true = []
            for i in range(len(adj_original)):
                for j in range(len(adj_original)):
                    if not graph_original.has_edge(i, j):
                        eval_pairs.append((i, j))
                        array_true.append(0)
                    elif graph_test.has_edge(i, j):
                        eval_pairs.append((i, j))
                        array_true.append(1)

            X_test_raw = extract_pair_features(graph_train, eval_pairs)
            X_test_scaled = scaler.transform(X_test_raw)
            X_test = X_test_scaled.reshape((X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

            array_pred = model.predict(X_test, batch_size=256, verbose=0).ravel()

            # --- 4. Compute metrics identically to avg_seq_all ---
            prec_per, recall_per, _ = precision_recall_curve(array_true, array_pred)
            prec_per = prec_per[::-1]
            recall_per = recall_per[::-1]
            aupr_value = np.trapz(prec_per, x=recall_per)
            auc_value = roc_auc_score(array_true, array_pred)
            avg_prec_value = average_precision_score(array_true, array_pred)

            aupr += aupr_value
            auc += auc_value
            avg_prec += avg_prec_value

            endtime = time.time()
            currentDT = datetime.datetime.now()
            with open('./result_all_elp/current.txt', 'a') as file_all:
                text_inside_single = (
                    f"single algo = {algo} file name = {file_name} ratio = {ratio} "
                    f"time = {endtime - starttime} sec date_time = {currentDT}\n"
                )
                file_all.write(text_inside_single)
                print(text_inside_single)

        # Return order matches auprgraph_all: (AUPR, AUC, AVG_PREC)
        return aupr / loop, auc / loop, avg_prec / loop

    def avg_seq_all(g, file_name, ratio, algo):
        start_time_ratio = time.time()
        aupr = 0
        recall = 0
        auc = 0
        avg_prec = 0
        acc_score = 0
        bal_acc_score = 0
        f1 = 0
        prec = 0
        loop = 50
        ratio = round(ratio, 1)
        graph_original = g
        print("avg sequential called for algo - " + str(algo) + " ratio - " + str(ratio))

        for single_iter in range(loop):
            print("old number of edges - " + str(len(graph_original.edges)) + " for ratio - " + str(ratio))
            adj_original = nx.adjacency_matrix(graph_original).todense()
            starttime = time.time()
            edges = np.array(list(graph_original.edges))
            nodes = list(range(len(adj_original)))
            np.random.shuffle(edges)
            edges_original = edges
            edges_train = np.array(edges_original, copy=True)
            np.random.shuffle(edges_train)
            edges_train = random.sample(list(edges_train), int(ratio * (len(edges_train))))

            graph_train = nx.Graph()
            graph_train.add_nodes_from(nodes)
            graph_train.add_edges_from(edges_train)
            adj_train = nx.adjacency_matrix(graph_train).todense()

            graph_test = nx.Graph()
            graph_test.add_nodes_from(nodes)
            graph_test.add_edges_from(edges_original)
            graph_test.remove_edges_from(edges_train)
            print("new number of edges - " + str(len(graph_train.edges)) + " for ratio - " + str(ratio))

            if algo == 'cn': prob_mat = cn(adj_train)
            if algo == 'ra': prob_mat = ra(adj_train)
            if algo == 'car': prob_mat = car(adj_train)
            if algo == 'cclp': prob_mat = cclp(adj_train)
            if algo == 'jc': prob_mat = jc(adj_train)
            if algo == 'pa': prob_mat = pa(adj_train)
            if algo == 'clp_id_main': prob_mat = clp_id_main(adj_train)
            if algo == 'aa': prob_mat = aa(adj_train)
            if algo == 'elp': prob_mat = elp(adj_train)
            if algo == 'clp_id': prob_mat = clp_id_main(adj_train, 25, 1.0)
            if algo == 'nlc': prob_mat = nlc(adj_train)
            if algo == 'cosp': prob_mat = cosp(adj_train)
            if algo == 'mfi': prob_mat = mfi(adj_train)
            if algo == 'cclp2': prob_mat = cclp2(adj_train)
            if algo == 'lp': prob_mat = local_path(adj_train)

            prob_mat = normalize(prob_mat)
            endtime = time.time()
            print('{} for probability matrix prediction'.format(endtime - starttime))

            array_true = []
            array_pred = []
            for i in range(len(adj_original)):
                for j in range(len(adj_original)):
                    if not graph_original.has_edge(i, j):
                        array_true.append(0)
                        array_pred.append(prob_mat[i][j])
                    if graph_test.has_edge(i, j):
                        array_true.append(1)
                        array_pred.append(prob_mat[i][j])

            pred = array_pred
            adj_test = array_true

            prec_per, recall_per, threshold_per = precision_recall_curve(adj_test, pred)
            prec_per = prec_per[::-1]
            recall_per = recall_per[::-1]
            aupr_value = np.trapz(prec_per, x=recall_per)
            auc_value = roc_auc_score(adj_test, pred)
            avg_prec_value = average_precision_score(adj_test, pred)

            test_pred_label = np.copy(pred)
            a = np.mean(test_pred_label)
            for i in range(len(pred)):
                test_pred_label[i] = 0 if pred[i] < a else 1

            recall_value = recall_score(adj_test, test_pred_label)
            acc_score_value = accuracy_score(adj_test, test_pred_label)
            bal_acc_score_value = balanced_accuracy_score(adj_test, test_pred_label)
            precision_value = precision_score(adj_test, test_pred_label)
            f1_value = f1_score(adj_test, test_pred_label)

            endtime = time.time()
            print('{} for metric calculation'.format(endtime - starttime))
            currentDT = datetime.datetime.now()
            print(str(currentDT))

            with open('./result_all_elp/current.txt', 'a') as file_all:
                text_inside_single = (
                    "single algo = " + algo + " file name = " + file_name +
                    " ratio = " + str(ratio) + " time = " +
                    str(endtime - starttime) + " sec date_time = " + str(currentDT) + "\n"
                )
                file_all.write(text_inside_single)
                print(text_inside_single)

            aupr += aupr_value
            recall += recall_value
            auc += auc_value
            avg_prec += avg_prec_value
            acc_score += acc_score_value
            bal_acc_score += bal_acc_score_value
            f1 += f1_value
            prec += precision_value

        currentDT = datetime.datetime.now()
        end_time_ratio = time.time()
        with open('./result_all_elp/current.txt', 'a') as file_all:
            text_inside = (
                "full algo = " + algo + " file name = " + file_name +
                " ratio = " + str(ratio) + " time = " +
                str(end_time_ratio - start_time_ratio) + " date_time = " + str(currentDT) + "\n"
            )
            file_all.write(text_inside)

        return aupr / loop, auc / loop, avg_prec / loop

    def result_parser_combine(file_name_array, algo_result_all_metric):
        algo_all = algo_result_all_metric

        for file_name in file_name_array:
            file_write_name = './result_all_elp/' + file_name + "_combine.xls"
            os.makedirs(os.path.dirname(file_write_name), exist_ok=True)
            wb_write = Workbook()
            AUPR = wb_write.add_sheet('AUPR', cell_overwrite_ok=True)
            AUC = wb_write.add_sheet('AUC', cell_overwrite_ok=True)
            AVG_PREC = wb_write.add_sheet('AVG PREC', cell_overwrite_ok=True)
            sheet_array = [AUPR, AUC, AVG_PREC]
            for sheet_single in sheet_array:
                sheet_single.write(0, 0, 'Ratio')
                sheet_single.write(1, 0, '0.1')
                sheet_single.write(2, 0, '0.2')
                sheet_single.write(3, 0, '0.3')
            current_algo = 1
            for algo in algo_all:
                single_algo_file = "./result_all_elp/result_" + str(algo) + '/' + file_name + ".xls"
                wb_read = xlrd.open_workbook(single_algo_file)
                main_sheet = wb_read.sheet_by_name('Sheet 1')
                for sheet_single in sheet_array:
                    sheet_single.write(0, current_algo, str(algo).upper())
                for row_read in range(3):
                    row_read += 1
                    row_write = row_read
                    for col_read in range(3):
                        col_read += 1
                        print("reading--" + file_name + " --of algo--" + algo)
                        value = round(float(main_sheet.cell(row_read, col_read).value), 3)
                        sheet_no = col_read - 1
                        sheet_array[sheet_no].write(row_write, current_algo, value)
                current_algo += 1
            wb_write.save(file_write_name)

        wb_dataset_write = Workbook()
        file_dataset_write_name = './result_all_elp/all_datasets_combine_elp.xls'
        sheet_name_array = ['AUPR', 'AUC', 'AVG PREC']
        AUPR_write = wb_dataset_write.add_sheet(sheet_name_array[0], cell_overwrite_ok=True)
        AUC_write = wb_dataset_write.add_sheet(sheet_name_array[1], cell_overwrite_ok=True)
        AVG_PREC_write = wb_dataset_write.add_sheet(sheet_name_array[2], cell_overwrite_ok=True)
        sheet_dataset_write_array = [AUPR_write, AUC_write, AVG_PREC_write]
        count = 0
        for file_name in file_name_array:
            file_read_name = './result_all_elp/' + file_name + "_combine.xls"
            wb_read = xlrd.open_workbook(file_read_name)
            sheet_read_array = [
                wb_read.sheet_by_name(sheet_name_array[0]),
                wb_read.sheet_by_name(sheet_name_array[1]),
                wb_read.sheet_by_name(sheet_name_array[2]),
            ]
            for sheet_no in range(len(sheet_read_array)):
                sheet_dataset_write_array[sheet_no].write(0, 1, 'Ratio')
                sheet_dataset_write_array[sheet_no].write(1 + count * 6, 1, '0.1')
                sheet_dataset_write_array[sheet_no].write(2 + count * 6, 1, '0.2')
                sheet_dataset_write_array[sheet_no].write(3 + count * 6, 1, '0.3')
                sheet_dataset_write_array[sheet_no].write(0, 0, 'FILE_NAME')
                sheet_dataset_write_array[sheet_no].write(1 + count * 6, 0, str(file_name))
                for ratio in range(3):
                    read_row = ratio + 1
                    write_row = ratio + 1 + count * 6
                    for algo_no in range(len(algo_all)):
                        read_col = algo_no + 1
                        write_col = algo_no + 2
                        value = sheet_read_array[sheet_no].cell(read_row, read_col).value
                        sheet_dataset_write_array[sheet_no].write(0, write_col, str(algo_all[algo_no]).upper())
                        sheet_dataset_write_array[sheet_no].write(write_row, write_col, value)
            count += 1
        wb_dataset_write.save(file_dataset_write_name)

    def read_txt(filename):
        G = nx.Graph()
        with open(filename, 'r') as file:
            for line in file:
                edge = line.strip().split()
                if len(edge) >= 2:
                    G.add_edge(int(edge[0]), int(edge[1]))
        return G

    def aupgraph_control_multiple_dataset_all(file_name_array):
        file_write_name = "./datasets_dynamic/data_info/current_all.txt"
        os.makedirs(os.path.dirname(file_write_name), exist_ok=True)
        algo_ego = ['feature_comm_opti']
        for algo in algo_ego:
            for file_name in file_name_array:
                ds = './datasets_dynamic/' + file_name
                G = read_txt(ds + '.txt')
                adj_mat_s = nx.adjacency_matrix(G)
                n = adj_mat_s.shape[0]
                print("nodes = " + str(n))
                adj_mat_d = adj_mat_s.todense()
                adj = adj_mat_d
                auprgraph_all(adj, file_name, algo)

    algo_result_ego = ['feature_comm_opti']
    file_name_array = ['Eu-core']

    aupgraph_control_multiple_dataset_all(file_name_array)
    result_parser_combine(file_name_array, algo_result_ego)

    print('That took {} seconds'.format(time.time() - starttime_full))
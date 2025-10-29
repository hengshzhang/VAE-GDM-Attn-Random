import math
import torch.utils.data
# from class_D_HCVAE import CVAE
import pandas as pd
import numpy as np
import torch
# from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering
# from torch import optim
import time
import csv
from pathlib import Path
from HCVAE_Attn_Generation import MatrixInformationCalculation



beta = 0.9
beta_consensus = 0.9
dist_consensus = 4.0
Length = 101
Order = 7
Cardinal = 6


def linguistic_matrix_translation(matrix):

    matrix_order = len(matrix)

    linguistic_matrix = np.zeros((matrix_order, matrix_order))

    for i in range(matrix_order):
        for j in range(matrix_order):
            linguistic_matrix[i, j] = matrix_order/2 + 2*np.log(matrix[i, j].item())/np.log(2)
    return linguistic_matrix


class MatrixSetConsensusCalculation(object):
    """Calculation to the relation information of consensus to matrix set"""
    """The number calculation of the vector_set in which the element is less than threshold alpha"""

    def number_count_to_vector(self, vector, alpha):
        vector_number = 0
        length = len(vector)
        for i in range(length):
            if vector[i] <= alpha: vector_number += 1
        return vector_number

    """Calculation of the mean matrix to the matrix set"""

    def matrix_iter_mean(self, matrix_iter):
        matrix_size = Order
        mean_matrix = torch.zeros(matrix_size, matrix_size)
        data_length = len(matrix_iter)
        for i in range(data_length):
            mean_matrix += (1 / data_length) * matrix_iter[i]
        return mean_matrix

    """Calculation to the distance between the mean matrix and matrix of matrix set"""

    def process_matrix_iter_distance(self, matrix_iter):
        mean_matrix = self.matrix_iter_mean(matrix_iter)
        datalength = len(matrix_iter)
        distance_iter = torch.zeros(datalength)
        for i in range(datalength):
            # distance_iter[i] = np.sqrt(np.sum(np.square(mean_matrix - matrix_iter[i])))
            distance_iter[i] = torch.tensor(np.linalg.norm(mean_matrix - matrix_iter[i]))
        # median_distance = torch.median(distance_iter)
        # mean_distance = torch.mean(distance_iter)
        # count_ditance = number_count_to_vector(distance_iter, mean_distance + 2)
        savefile = 'res/'
        file_name = savefile + 'matrix_distance_to_mean.csv'
        df = pd.DataFrame(distance_iter)
        df.to_csv(file_name, index=False)
        return distance_iter

    """Calculation to the distance between the final_consensus_matrix matrix and matrix of matrix set"""

    def matrix_set_distance_to_final_matrix(self, matrix_set, final_consensus_matrix):
        final_matrix = final_consensus_matrix
        datalength = len(matrix_set)
        distance_iter = torch.zeros(datalength)
        for i in range(datalength):
            # distance_iter[i] = np.sqrt(np.sum(np.square(mean_matrix - matrix_iter[i])))
            distance_iter[i] = torch.tensor(np.linalg.norm(final_matrix - matrix_set[i]))
        # median_distance = torch.median(distance_iter)
        # mean_distance = torch.mean(distance_iter)
        # count_ditance = number_count_to_vector(distance_iter, mean_distance + 2)
        return distance_iter


    """Matrix_set clustering via K-means"""

    def consistent_matrix_clustering(self, consistent_matrix, matrix_order, cluster_number):
        matrix_number = len(consistent_matrix)
        r = matrix_order
        vector_size = int(0.5 * (r) * (r - 1))
        vector_to_matrix = np.zeros((matrix_number, vector_size))
        for i in range(matrix_number):
            temp_matrix = consistent_matrix[i]
            vector_to_matrix_temp = MatrixInformationCalculation(). \
                matrix_normalize(temp_matrix, matrix_order)
            vector_to_matrix[i] = np.asarray(MatrixInformationCalculation().matrix_to_uptringle_vector(
                vector_to_matrix_temp, matrix_order))
        # print(vector_to_matrix)
        # matrix_label, matrix_centroids = spectral_clustering().data_set_spectral_clustering(vector_to_matrix,4)
        result = SpectralClustering(n_clusters=cluster_number, affinity='nearest_neighbors', random_state=42)
        result.fit(vector_to_matrix)
        matrix_label = result.labels_
        # matrix_centroids = result.cluster_centers_
        print("matrix_label", matrix_label)
        # print("matrix_centroids",matrix_centroids)
        return matrix_label # matrix_centroids

    """Hierarchical calculation of the final consensus matrix via the clustering of matrix set"""

    def final_matrix_calculation_optimize_attention(self, matrix_data_set, matrix_order, cluster_number):
        m = cluster_number
        matrix_labels = self.consistent_matrix_clustering(matrix_data_set, matrix_order,
                                                                            cluster_number)
        matrix_number = len(matrix_data_set)
        cluster_temp_matrix_set = []
        total_temp_matrix_set = []
        generating_matrix_to_self_attention = torch.zeros(matrix_number, matrix_order, matrix_order)
        cluster_indices = []
        for k in range(m):
            count = 0
            cluster_temp_matrix_set.clear()
            cluster_indices.clear()
            for i in range(matrix_number):
                if matrix_labels[i] == k:
                    cluster_temp_matrix_set.append(matrix_data_set[i])
                    count += 1
                    print(f'cluster{k}:', i)
                    cluster_indices.append(i)
            temp_total_matrix_to_cluster, generating_matrix_set = \
                self.consensus_matrix_with_optimal_attention(cluster_temp_matrix_set, matrix_order)
            cluster_set_distance_to_fusion_matrix = \
                self.matrix_set_distance_to_final_matrix(generating_matrix_set, temp_total_matrix_to_cluster)
            print(f'cluster_set_distance_to_fusion_matrix', cluster_set_distance_to_fusion_matrix)
            total_temp_matrix_set.append(temp_total_matrix_to_cluster)
            middle_index = 0
            for j in cluster_indices:
                generating_matrix_to_self_attention[j] = generating_matrix_set[middle_index]
                middle_index += 1
        final_consensus_matrix, final_generating_matrix_set = \
            self.consensus_matrix_with_optimal_attention(total_temp_matrix_set, matrix_order)
        distance_to_final_generating_matrix_set = \
            self.matrix_set_distance_to_final_matrix(final_generating_matrix_set, final_consensus_matrix)
        print(f'distance_to_final_generating_matrix_set', distance_to_final_generating_matrix_set)
        return final_consensus_matrix, generating_matrix_to_self_attention

    """Consensus matrix calculation via the self attention to the matrix reaching consensus, 
    and the mean matrix calculation is optimized"""

    def consensus_matrix_with_optimal_attention(self, matrix_data_set, matrix_order):
        matrix_number = len(matrix_data_set)
        r = matrix_order
        vector_size = int(0.5 * (r) * (r - 1))
        vector_set = torch.zeros(matrix_number, vector_size)
        original_vector_set = torch.zeros(matrix_number, vector_size)
        final_generating_matrix = torch.zeros(matrix_number, matrix_order, matrix_order)
        for i in range(matrix_number):
            original_vector_set[i] = MatrixInformationCalculation().matrix_to_uptringle_vector(matrix_data_set[i], r)
        for i in range(matrix_number):
            vector_set[i] = original_vector_set[i]
        mean_vector, final_vector_set = SelfAttentionWithOptimize().self_attention_calculation(vector_set, matrix_number)
        mean_matrix = MatrixInformationCalculation(). \
            uptriangle_vector_to_rematrix(mean_vector, vector_size, matrix_order)
        for i in range(matrix_number):
            final_generating_matrix[i] = MatrixInformationCalculation()\
                .uptriangle_vector_to_rematrix(final_vector_set[i], vector_size, matrix_order)
        print("mean_matrix_with_optimal_attention:", mean_matrix)
        return mean_matrix, final_generating_matrix


class SelfAttentionWithOptimize(object):
    """The class used to calculate of the self attention of matrix with optimization"""
    """Given the data set and corresponding weight vector, make calculation of the average data"""

    def calculation_average_of_data_set(self, data_set, weight_vector):
        vector_length = len(data_set[0])
        vector_number = len(data_set)
        average_of_data_set = torch.zeros(vector_length)
        for i in range(vector_number):
            average_of_data_set += weight_vector[i] * data_set[i]
        return average_of_data_set

    """The differance calculation to the data"""

    @staticmethod
    def calculation_distance(y_true, y_pred):
        """compute distance between the matrices or vectors"""
        data_number = len(y_true)
        length = 0
        for i in range(data_number):
            if y_true[i] > 0.00001: length += 1
        temp_sum = 0
        for i in range(length):
            temp_sum += pow(y_true[i] - y_pred[i], 2)
        return math.sqrt(temp_sum)

    """The optimal update of the combination of data set """

    def calculation_combination_of_data_set(self, data_set, weight_vector):
        # vector_length = len(data_set[0])
        """Initialize the relation parameters:"""
        vector_number = len(data_set)
        calculated_weight_vector = torch.zeros(vector_number)
        update_weight_vector = torch.zeros(vector_number)
        r = int(0.5 * (Order-1) * Order)
        combination_of_data_tmp = torch.zeros(r)
        """Calculation of the last combination of data set:"""
        for i in range(vector_number):
            combination_of_data_tmp += data_set[i] * weight_vector[i]
        combination_of_data_last = combination_of_data_tmp

        """Update the weight vector of combination of data set via learning:"""
        learning_rate = 1e-3
        # train_times = 1
        # for epoch in range(train_times):
        for i in range(vector_number):
            update_weight_vector[i] = torch.dot(data_set[i], combination_of_data_last)
            calculated_weight_vector[i] = weight_vector[i] + learning_rate * update_weight_vector[i]

        """calculated_weight_vector normalization:"""
        weight_sum = 0
        for k in range(vector_number):
            weight_sum += calculated_weight_vector[i]
        for i in range(vector_number):
            calculated_weight_vector[i] = calculated_weight_vector[i] / weight_sum

        """Calculation of the current combination of data set:"""
        combination_of_data_tmp = torch.zeros(r)
        for i in range(vector_number):
            combination_of_data_tmp += data_set[i] * calculated_weight_vector[i]
        combination_of_data_current = combination_of_data_tmp

        return combination_of_data_current, calculated_weight_vector

    """Calculation of data set, which is the average of the differences 
    between the data and the mean to date set"""

    def calculation_consensus_of_data_set(self, data_set, weight_of_data_set):
        matrix_number = len(data_set)
        vector_length = len(data_set[0])
        combination_data_mean = torch.zeros(vector_length)
        for p in range(matrix_number):
            combination_data_mean += data_set[p] * weight_of_data_set[p]
        consensus_to_set = 0
        for q in range(matrix_number):
            consensus_of_data = self.calculation_distance(combination_data_mean, data_set[q])
            #consensus_to_set += consensus_of_data / matrix_number
            consensus_to_set += consensus_of_data
        return consensus_to_set/matrix_number

    """Each data set is changed via the cosine similarity between the data and differance of the 
       data and combination of data, and the cosine similarity is computed as weight of the data
       set via sigmoid function and normalization. Especially, the computation of combination of
       data is optimized"""

    def self_attention_calculation(self, data_set, combination_number, attention_number=15):
        #global final_combination_data
        vector_length = len(data_set[0])
        matrix_number = combination_number
        print(f'self_attention_calculation matrix number', matrix_number)
        generation_of_matrix_set = torch.zeros(matrix_number, vector_length)
        tmp_matrix_set = torch.zeros(matrix_number, vector_length)
        differance_of_combination_data = torch.zeros(matrix_number, vector_length)
        final_consensus_matrix = torch.zeros(Order, Order)
        # final_combination_data_set = torch.zeros(matrix_number, vector_length)
        weight_of_data_set = torch.ones(matrix_number) / matrix_number
        for i in range(matrix_number):
            generation_of_matrix_set[i] = data_set[i]
            tmp_matrix_set[i] = data_set[i]
        initial_consensus_of_set = self.calculation_consensus_of_data_set(generation_of_matrix_set, weight_of_data_set)
        print(f'initial_consensus_of_data_set', initial_consensus_of_set)
        train_time = attention_number
        combination_of_data = self.calculation_average_of_data_set(generation_of_matrix_set, weight_of_data_set)

        weight_of_combination_data = torch.ones(matrix_number, matrix_number) / matrix_number
        weight_of_update = torch.zeros(matrix_number, matrix_number)
        for epoch in range(train_time):
            for j in range(matrix_number):
                # projection_of_data_set = (projection_of_data_set + projection_of_generate_data[j]) * 0.5
                differance_of_combination_data[j] = generation_of_matrix_set[j] - combination_of_data

                weight_sum = 0
                for k in range(matrix_number):
                    vector_similarity = torch.dot(differance_of_combination_data[j], generation_of_matrix_set[k])
                    # weight_of_update[j, k] = vector_similarity
                    weight_of_update[j, k] = 1 / (1 + torch.exp(-vector_similarity))

                    weight_of_combination_data[j, k] = weight_of_combination_data[j, k]+1e-3*weight_of_update[j, k]
                    weight_sum += weight_of_combination_data[j, k]
                for k in range(matrix_number):
                    weight_of_combination_data[j, k] = weight_of_combination_data[j, k] / weight_sum
                average_projection_of_data = self.calculation_average_of_data_set(generation_of_matrix_set,
                                                                                  weight_of_combination_data[j])
                generation_of_matrix_set[j] = average_projection_of_data

            for j in range(matrix_number):
                generation_of_matrix_set[j] = generation_of_matrix_set[j]*0.5 + tmp_matrix_set[j] * 0.5
                tmp_matrix_set[j] = generation_of_matrix_set[j]

            combination_of_data, weight_of_data_set = self.calculation_combination_of_data_set(
                generation_of_matrix_set, weight_of_data_set)

            aggregation_matrix = MatrixInformationCalculation().\
                uptriangle_vector_to_rematrix(combination_of_data, vector_length, Order)

            consensus_of_combination = self.calculation_consensus_of_data_set(generation_of_matrix_set,
                                                                              weight_of_data_set)
            print(f'combination_data_consensus{epoch}', consensus_of_combination)

            geometric_mean = np.zeros(Order)
            if epoch < 3 or epoch == train_time - 1:
                for j in range(Order):
                    geometric_mean[j] = np.prod(np.asarray(aggregation_matrix[j])) ** (1 / Order)
                matrix_order = np.argsort(geometric_mean)[::-1]
                if epoch < 3:
                    print(f'{epoch} aggregation_matrix:', aggregation_matrix)
                if epoch == train_time - 1:
                    print(f'The final aggregation_matrix_order:', matrix_order)
        # final_combination_data_distance = self.calculation_distance(mean_of_data_set, final_combination_data)
        # print(f'final_combination_data_distance', final_combination_data_distance)
        return combination_of_data, generation_of_matrix_set


def matrix_set_reading(path):
    matrix_set = []
    # i = 0
    folder = Path(path)
    for csv_file in folder.glob("*.csv"):
        try:
            with open(path + "/" + csv_file.name, 'r', encoding='utf-8') as file:
                df = csv.reader(file)
                rows, cols = map(int, next(df))
                matrix_data = []
                for _ in range(rows):
                    row = list(map(float, next(df)))
                    matrix_data.append(row)
                matrix_set.append(torch.tensor(matrix_data))
                # print(f"Read: {csv_file.name} (matrix_data: {matrix_set[i]})")
                # i += 1
        except Exception as e:
            print(f"Reading {csv_file.name} failure: {str(e)}")
    return matrix_set



def main():

    path = "./consistency_random/200_7_6"
    matrix_set = matrix_set_reading(path)
    matrix_order = len(matrix_set[0])

    """Calculation of the consensus matrix with optimal computation to combination of matrix without
     the clustering"""
    consensus_start = time.time()
    consensus_matrix_with_optimal_attention, generating_matrix_no_clustering = MatrixSetConsensusCalculation(). \
        consensus_matrix_with_optimal_attention(matrix_set, matrix_order)
    consensus_total_time = time.time() - consensus_start
    print(f"Total CRP time: {consensus_total_time:.4f}s")
    distance_to_consensus_matrix_optimal_attention = MatrixSetConsensusCalculation(). \
        matrix_set_distance_to_final_matrix(generating_matrix_no_clustering, consensus_matrix_with_optimal_attention)
    MatrixInformationCalculation().candidates_sort_with_geometric_mean(consensus_matrix_with_optimal_attention)
    """Calculation of the consensus matrix with optimal computation to combination of matrix with
         the clustering"""
    cluster_number = 5
    final_consensus_matrix_optimal_attention, generating_matrix_with_clustering = MatrixSetConsensusCalculation(). \
        final_matrix_calculation_optimize_attention(matrix_set, matrix_order, cluster_number)
    matrix_distance_to_optimal_attention = MatrixSetConsensusCalculation(). \
        matrix_set_distance_to_final_matrix(generating_matrix_with_clustering,
                                            final_consensus_matrix_optimal_attention)
    MatrixInformationCalculation().candidates_sort_with_geometric_mean(final_consensus_matrix_optimal_attention)

    # mean_matrix_to_ge_consistency_matrix = MatrixSetConsensusCalculation().matrix_iter_mean(re_consistent_matrix_iter)
    # distances_to_ge_consistency_matrix_mean = MatrixSetConsensusCalculation()\
    #     .matrix_set_distance_to_final_matrix(re_consistent_matrix_iter, mean_matrix_to_ge_consistency_matrix)
    """Print and save the relation information to consensus of matrix"""
    print("distance_to_consensus_matrix_optimal_attention_no_clustering", distance_to_consensus_matrix_optimal_attention)
    # print("matrix_distance_to_optimal_attention_with_clustering", matrix_distance_to_optimal_attention)
    # print(f'distances_to_ge_consistency_matrix_mean', distances_to_ge_consistency_matrix_mean)
    savefile = 'res/'
    file_name = savefile + 'distance_to_consensus_matrix_optimal_attention_no_clustering.csv'
    df = pd.DataFrame(distance_to_consensus_matrix_optimal_attention)
    df.to_csv(file_name, index=False)
    file_name = savefile + 'matrix_distance_to_optimal_attention_with_clustering.csv'
    df = pd.DataFrame(matrix_distance_to_optimal_attention)
    df.to_csv(file_name, index=False)


if __name__ == '__main__':
    main()
    print("the end")

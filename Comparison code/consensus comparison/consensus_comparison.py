import math
import torch.utils.data
from class_HCVAE_Attn_R import CVAE
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from sklearn.cluster import SpectralClustering

beta = 0.9
beta_consensus = 0.9
dist_consensus = 4.0
Length = 101
Order = 8
Cardinal = 8
lr = 1e-5  # learning rate
train_time = 2000


def find_nearest_one(matrix, matrix_set):
    temp_x = matrix.detach().numpy()
    matrix_number = len(matrix_set)
    distance_iter = torch.zeros(matrix_number)
    for i in range(matrix_number):
        distance_iter[i] = torch.tensor(np.linalg.norm(temp_x - matrix_set[i].detach().numpy()))
    min_index = distance_iter.argmin()
    nearest_x = matrix_set[min_index]
    return nearest_x


class MatrixSetLoader(object):

    """Read the original data from the another type excel files"""

    def read_matrix_set_from_excel(self, path):

        temp_matrices = []
        folder = Path(path)
        for file in folder.glob("*.xls"):
            file_path = path + "/" + file.name
            temp_matrix = pd.read_excel(file_path, header=None, skiprows=3, usecols="E:L", nrows=8)
            temp_matrices.append(np.array(temp_matrix))
        length = len(temp_matrices)
        order = np.size(temp_matrices[0], 0)
        expert_matrices = torch.zeros(length, order, order)
        for i in range(length):
            matrix = temp_matrices[i]
            for k in range(order):
                for p in range(order):
                    expert_matrices[i, k, p] = pow(math.sqrt(1.99), matrix[k, p] - Cardinal / 2)
        return expert_matrices

    """Calculation to the consistency matrix set of original matrix set which is existed at the theory"""

    def calculation_consistency_matrix_iter(self, matrix_iter):
        matrix_size = len(matrix_iter[0])
        # data_length = Length + 1
        expert_matrix = matrix_iter
        data_length = len(matrix_iter)
        # print(expert_matrix[1])
        consistent_expertmatrix_iter = torch.zeros(data_length, matrix_size, matrix_size)
        geometric = np.zeros(matrix_size)
        consistency_matrix = np.zeros((matrix_size, matrix_size))
        # geometric_sum=0
        for i in range(1, data_length + 1):
            temp_matrix = np.array(expert_matrix[i - 1])
            for j in range(0, matrix_size):
                length = matrix_size
                geometric[j] = (temp_matrix[j].prod()) ** (1 / length)
                # print(geometric[j])
            for k in range(0, matrix_size):
                for l in range(0, matrix_size):
                    consistency_matrix[k, l] = geometric[k] / geometric[l]
                    # print(consistency_matrix[k,l])
            consistent_expertmatrix_iter[i - 1] = torch.tensor(consistency_matrix)
        return consistent_expertmatrix_iter



class MatrixInformationCalculation(object):
    """The calculation to the relation information of matrix set"""
    """The function is translated the original matrix into the normalize matrix 
    in which the values are in interval [0,1]"""

    def matrix_normalize(self, matrix, order):
        normalize_matrix = torch.zeros(order, order)
        for i in range(0, order):
            for j in range(0, order):
                temp = 0.5 * (1 + math.log(matrix[i, j], order / 2))
                if temp > 1: temp = 1
                if temp < 0: temp = 0
                normalize_matrix[i, j] = temp
        return normalize_matrix

    """Translate the normalize matrix to the original matrix"""

    @staticmethod
    def reverse_normalize_vector(vector, order):
        temp_vector = vector
        v_size = len(temp_vector)
        reverse_vector = torch.zeros(v_size)
        for i in range(v_size):
            base = order / 2
            index = 2 * temp_vector[i] - 1
            temp_value = math.pow(base, index)
            reverse_vector[i] = temp_value
        return reverse_vector

    """Translate the matrix to the upper triangle vector"""


    def matrix_to_uptringle_vector(self, matrix, order):
        temp_matrix = matrix
        r = order
        vector_size = int(0.5 * (r) * (r - 1))
        # print(vector_size)
        uptringle_vector = torch.zeros(vector_size)
        k = 0
        for i in range(0, r - 1):
            for j in range(i + 1, r):
                uptringle_vector[k] = temp_matrix[i][j]
                k += 1
        return uptringle_vector

    """Translate the upper triangle vector as the matrix """


    @staticmethod
    def uptriangle_vector_to_rematrix(vector, vector_size, order):
        uptriangle_vector = vector
        l = vector_size
        n = order
        re_matrix = torch.zeros(n, n)
        k = 0
        for i in range(0, n - 1):
            for j in range(i + 1, n):
                if k >= l: break
                re_matrix[i][j] = uptriangle_vector[k]
                re_matrix[j][i] = 1 / re_matrix[i][j]
                k += 1
            re_matrix[i][i] = 1.0
        re_matrix[n - 1][n - 1] = 1.0
        return re_matrix

    """Computation of consistency index to the matrix"""

    def calculat_matrix_ci(self, original_matrix, original_matrix_star):
        ci_matrix = np.zeros((len(original_matrix), len(original_matrix)))
        matrix_order = len(original_matrix)
        for i in range(matrix_order):
            for j in range(matrix_order):
                ci_matrix[i][j] = original_matrix[i][j] / original_matrix_star[i][j]
        sum_list = ci_matrix.sum(1)
        temp_matrix_ci = sum(sum_list) / len(sum_list)
        matrix_ci = (temp_matrix_ci - matrix_order) / (matrix_order - 1)
        return matrix_ci

    """Calculation of the theory consistent matrix to each matrix"""

    def calculat_matrix_consistent(self, matrix, order):
        matrix_size = order
        temp_matrix = matrix
        geometric = np.zeros(matrix_size)
        matrix_consistent = np.zeros((matrix_size, matrix_size))
        # geometric_sum=0
        for j in range(0, matrix_size):
            length = matrix_size
            geometric[j] = (temp_matrix[[j]].prod()) ** (1 / length)
            # print(geometric[j])
        for k in range(0, matrix_size):
            for l in range(0, matrix_size):
                matrix_consistent[k, l] = geometric[k] / geometric[l]
                # print(consistency_matrix[k,l])
        return matrix_consistent

    """Comparing with the original matrix, analysis the changes of the order of the factors
     which is calculated via the generation expert matrix"""



    def candidates_sort_with_geometric_mean(self, matrix):
        matrix_order = len(matrix)
        geometric_mean = torch.zeros(matrix_order)
        for i in range(matrix_order):
            geometric_mean[i] = torch.pow(torch.prod(matrix[i]), 1/matrix_order)
        candidates_sort, sort_index = torch.sort(geometric_mean)
        print(f'Rank of candidates:', sort_index)



class CongcliConensusReachProcess(MatrixInformationCalculation):
    """Calculation to the relation information of consensus to matrix set"""
    """The number calculation of the vector_set in which the element is less than threshold alpha"""

    def __init__(self, consistent_threshold, consensus_threshold):

        self.consistent_threshold = consistent_threshold
        self.consensus_threshold = consensus_threshold

    def number_count_to_vector(self, vector, alpha):
        vector_number = 0
        length = len(vector)
        for i in range(length):
            if vector[i] <= alpha: vector_number += 1
        return vector_number

    """Calculation of the mean matrix to the matrix set"""

    def matrix_iter_mean(self, matrix_iter):
        matrix_size = Order
        mean_matrix = np.zeros((matrix_size, matrix_size))
        data_length = len(matrix_iter)
        for i in range(data_length):
            mean_matrix += (1 / data_length) * matrix_iter[i]
        # print(f'mean_matrix',mean_matrix)
        return mean_matrix

    """Calculation to the consistent measure between the mean matrix and matrix of matrix set"""

    def matrix_iter_consistent_measures(self, matrix_iter):
        mean_matrix = self.matrix_iter_mean(matrix_iter)
        matrix_number = len(matrix_iter)
        matrix_order = len(matrix_iter[0])
        consistent_measure = np.zeros(matrix_number)
        for i in range(matrix_number):
            matrix_tmp = matrix_iter[i]
            matrix_distance = 0
            for k in range(matrix_order):
                for l in range(matrix_order):
                    matrix_distance += abs(matrix_tmp[k,l] - mean_matrix[k, l])
            consistent_measure[i] = 1 - matrix_distance/((matrix_order)*(matrix_order-1))
        # print(f'matrix sets consistent_measures', consistent_measure)
        return consistent_measure


    """Separating matrix set to consensus and no_consensus matrix set"""

    def matrix_set_separation(self, matrix_iter):

        consistent_iter = self.matrix_iter_consistent_measures(matrix_iter)

        matrix_number = len(consistent_iter)

        matrix_acceptable = []
        matrix_unacceptable = []

        consistent_measure_acceptable = []
        consistent_measure_unacceptable = []

        for i in range(matrix_number):
            if consistent_iter[i] > self.consistent_threshold:
                matrix_acceptable.append(matrix_iter[i])
                consistent_measure_acceptable.append(consistent_iter[i])
            else:
                matrix_unacceptable.append(matrix_iter[i])
                consistent_measure_unacceptable.append(consistent_iter[i])
        print(f'consistent_measure_acceptable: ', consistent_measure_acceptable)
        print(f'consistent_measure_unacceptable: ', consistent_measure_unacceptable)
        return matrix_acceptable, matrix_unacceptable, \
               consistent_measure_acceptable, consistent_measure_unacceptable


    def matrix_set_consensus_measure(self, matrix_acceptable, matrix_iter):
        acceptable_number = len(matrix_acceptable)
        matrix_number = len(matrix_iter)
        consensus_measure = acceptable_number/matrix_number
        print(f'consensus_measure', consensus_measure)
        return consensus_measure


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
            vector_to_matrix[i] = MatrixInformationCalculation().matrix_to_uptringle_vector(vector_to_matrix_temp, matrix_order)
        # print(vector_to_matrix)
        # matrix_label, matrix_centroids = spectral_clustering().data_set_spectral_clustering(vector_to_matrix,4)
        # result = KMeans(n_clusters=cluster_number, max_iter=100)
        result = SpectralClustering(n_clusters=cluster_number, affinity='nearest_neighbors', random_state=42)
        result.fit(vector_to_matrix)
        matrix_label = result.labels_
        matrix_centroids = result.cluster_centers_
        print("matrix_label", matrix_label)
        # print("matrix_centroids",matrix_centroids)
        return matrix_label, matrix_centroids


    def matrix_set_CRP(self, matrix_set):

        matrix_acceptable, matrix_unacceptable, \
        consistent_measure_acceptable, consistent_measure_unacceptable \
            = self.matrix_set_separation(matrix_set)
        consensus_measure = self.matrix_set_consensus_measure(matrix_acceptable, matrix_set)

        iteration_number = 0

        matrix_order = len(matrix_acceptable[0])

        mean_matrix = np.zeros((matrix_order,matrix_order))

        while consensus_measure < self.consensus_threshold:
            max_unacceptable_index = max(enumerate(consistent_measure_unacceptable), key=lambda x: x[1])[0]
            print(f'max_unacceptable_index', max_unacceptable_index)
            moderator_distances = self.matrix_set_distance_to_final_matrix(matrix_acceptable,
                                                                       matrix_unacceptable[max_unacceptable_index])
            print(f'moderator_distances', moderator_distances)
            min_acceptable_index = min(enumerate(moderator_distances), key=lambda x: x[1])[0]
            print(f'min_acceptable_index', min_acceptable_index)

            print(f'unacceptable matrix', matrix_unacceptable[max_unacceptable_index])
            print(f'moderator matrix', matrix_acceptable[min_acceptable_index])

            adjustment_matrix = matrix_unacceptable[max_unacceptable_index]
            moderator_matrix = matrix_acceptable[min_acceptable_index]
            mean_matrix = self.matrix_iter_mean(matrix_set)
            adjusted_matrix = self.unacceptable_matrix_adjustment(adjustment_matrix, moderator_matrix, mean_matrix)
            matrix_unacceptable[max_unacceptable_index] = adjusted_matrix
            matrix_set = np.concatenate((matrix_unacceptable, matrix_acceptable), axis=0)
            matrix_acceptable, matrix_unacceptable, \
            consistent_measure_acceptable, consistent_measure_unacceptable \
                = self.matrix_set_separation(matrix_set)
            consensus_measure = self.matrix_set_consensus_measure(matrix_acceptable, matrix_set)
            iteration_number += 1
        print(f'iteration_number', iteration_number)
        return mean_matrix


    def unacceptable_matrix_adjustment(self, adjustment_matrix, moderator_matrix, mean_matrix):
        matrix_order = len(adjustment_matrix)
        adjusted_matrix = np.zeros((matrix_order, matrix_order))
        for i in range(matrix_order):
            adjusted_matrix[i,i] = 0.5
            for j in range(i+1, matrix_order):
                if (adjustment_matrix[i, j] < moderator_matrix[i,j]) and (moderator_matrix [i, j] < mean_matrix[i,j]):
                    adjusted_matrix[i, j] = moderator_matrix[i,j] - 0.002
                    adjusted_matrix[j, i] = 1 - adjusted_matrix[i, j]
                else:
                    if (adjustment_matrix[i, j] < mean_matrix[i,j]) and (mean_matrix[i,j] < moderator_matrix[i, j]):
                        adjusted_matrix[i, j] = mean_matrix[i,j] - 0.002
                        adjusted_matrix[j, i] = 1 - adjusted_matrix[i, j]
                    else:
                        if (adjustment_matrix[i, j] > mean_matrix[i,j]) and (mean_matrix[i,j] > moderator_matrix[i, j]):
                            adjusted_matrix[i, j] = mean_matrix[i, j] + 0.002
                            adjusted_matrix[j, i] = 1 - adjusted_matrix[i, j]
                        else:
                            if(adjustment_matrix[i, j] > moderator_matrix[i, j]) and (moderator_matrix[i, j] > mean_matrix[i,j]):
                                adjusted_matrix[i, j] = moderator_matrix[i, j] + 0.002
                                adjusted_matrix[j, i] = 1 - adjusted_matrix[i, j]
                            else:
                                adjusted_matrix[i, j] = adjustment_matrix[i, j]
                                adjusted_matrix[j, i] = 1 - adjusted_matrix[i, j]
        return adjusted_matrix



class MatrixSetComparisonAnalysis(object):

    def order_difference_calculation(self, original_order_serial, order_serial):

        order_number = len(order_serial)

        order_difference = np.zeros(order_number)

        for i in range(order_number):
            if i == 0:
                if original_order_serial[i] != order_serial[i]:
                    order_difference[i] = 1 + 0.5
                else:
                    order_difference[i] = 0
            else:
                if original_order_serial[i] != order_serial[i]:
                    order_difference[i] = 1
                else:
                    order_difference[i] = 0
        total_order_difference = np.sum(order_difference)

        print(f'===============================================')
        print(f'original_order_serial', original_order_serial)
        print(f'order_serial', order_serial)
        print(f'order_difference', order_difference)
        print(f'total_order_difference', total_order_difference)
        return total_order_difference


    def matrix_metric_calculation(self, matrix):
        matrix_order = len(matrix)
        ranking_values = np.zeros(matrix_order)
        #ranking = np.zeros(matrix_order)
        ranking_values_sum = 0
        # print(f'The first element of matrix:', matrix[0, 0])
        if abs(matrix[0, 0] - 0.5) < 1e-5:
            for i in range(matrix_order):
                ranking_values[i] = np.sum(matrix[i])/matrix_order
                ranking_values_sum += ranking_values[i]
        else:
            if abs(matrix[0, 0] - 1.0) < 1e-5:
                for i in range(matrix_order):
                    ranking_values[i] = np.prod(matrix[i])**(1/matrix_order)
                    ranking_values_sum += ranking_values[i]
            else:
                print(f'The matrix is not satisfied!')
                return
        for j in range(matrix_order):
            ranking_values[j] = ranking_values[j] / ranking_values_sum
        ranking = np.argsort(ranking_values)[::-1]
        return ranking_values, ranking


    def calculation_comparison_differences(self, original_ranking_value, ranking_value, original_ranking, ranking,
                                           original_matrix, matrix):
        matrix_order = len(original_ranking_value)
        tmp_value_difference = 0
        tmp_matrix_difference = 0
        for i in range(matrix_order):
            tmp_value_difference += np.power(original_ranking_value[i] - ranking_value[i], 2)
        ranking_value_difference = np.sqrt(tmp_value_difference)
        for i in range(matrix_order):
            for j in range(matrix_order):
                tmp_matrix_difference += np.power(original_matrix[i, j] - matrix[i, j], 2)
        matrix_difference = np.sqrt(tmp_matrix_difference)
        ranking_difference = self.order_difference_calculation(original_ranking, ranking)
        #print(f"ranking_differences", i, ranking_value_differences[i], ranking_differences[i])
        return ranking_value_difference, ranking_difference, matrix_difference



    def comparison_results_obtained(self, matrix_set, consensus_matrix, name):
        #print(f' consensus_matrix', consensus_matrix)
        consensus_ranking_values, consensus_rankings = self.matrix_metric_calculation(consensus_matrix)
        print(f'consensus_ranking_values', consensus_ranking_values)
        print(f'consensus_rankings', consensus_rankings)
        matrix_number = len(matrix_set)
        file_name = f"./comparison_result/{name}_comparison_differences.csv"
        # print(f'file_name', file_name)
        with open(file_name, 'w', newline='', encoding='utf-8') as csvfile:
            csvfile.write("No.,  value_difference,  order difference, matrix difference, \n")
            for i in range(matrix_number):
                matrix = matrix_set[i]
                ranking_values, rankings = self.matrix_metric_calculation(matrix)
                ranking_value_difference, ranking_difference, matrix_difference = \
                    self.calculation_comparison_differences(ranking_values, consensus_ranking_values, rankings,
                                                            consensus_rankings, matrix, consensus_matrix)
                # print(f"ranking_differences", i, ranking_value_differences[i], ranking_differences[i])
                str_No = str(i)
                str_value_difference = str(ranking_value_difference)
                str_ranking_difference = str(ranking_difference)
                str_matrix_difference = str(matrix_difference)
                write_row = str_No + ',' + str_value_difference + ',' + str_ranking_difference + ',' \
                            + str_matrix_difference
                csvfile.write(write_row)
                csvfile.write('\n')




def average_of_vector_set(vector_set):
    vector_set_average = vector_set[0]
    vector_set_length = len(vector_set)
    for i in range(1, vector_set_length):
        vector_set_average += vector_set[i]
    vector_set_average = vector_set_average/vector_set_length
    return vector_set_average


"""Define the validation process of the Discrete HCVAE"""


def valid(model, valid_raw_matrix, expert_set, matrix_order):
    # model.eval()
    matrix_valid = valid_raw_matrix
    valid_loss = 0
    matrix_number = len(matrix_valid)
    re_expert_matrix_iter = torch.zeros(matrix_number, matrix_order, matrix_order)
    for i in range(0, matrix_number):
        temp_x = matrix_valid[i]
        temp_v = find_nearest_one(temp_x, expert_set)
        temp_y = MatrixInformationCalculation().calculat_matrix_consistent(temp_x, matrix_order)
        temp_x_ci = MatrixInformationCalculation().calculat_matrix_ci(temp_x, temp_y)
        print("temp_x_ci:", temp_x_ci, "\n")
        normal_x = MatrixInformationCalculation().matrix_normalize(temp_x, matrix_order)
        normal_v = MatrixInformationCalculation().matrix_normalize(temp_v, matrix_order)
        normal_y = MatrixInformationCalculation().matrix_normalize(temp_y, matrix_order)
        x = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_x, matrix_order)
        v = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_v, matrix_order)
        y = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_y, matrix_order)
        re_matrices_set = []
        for k in range(1):
            ge_matrices, mu_e, mu_d, sigma, attn_list = model(x, v, y)
            re_matrices_set.append(ge_matrices)
        re_matrixs = average_of_vector_set(re_matrices_set)
        re_matrixs_len = len(re_matrixs)
        rv_matrixs = MatrixInformationCalculation().reverse_normalize_vector(re_matrixs, matrix_order)
        re_expert_matrix = MatrixInformationCalculation().uptriangle_vector_to_rematrix(rv_matrixs, re_matrixs_len,
                                                                                        matrix_order)
        re_expert_consistent_matrix = MatrixInformationCalculation().calculat_matrix_consistent(re_expert_matrix,
                                                                                                matrix_order)
        re_expert_matrix_iter[i] = re_expert_matrix
        # if i < 20:
        #     print(f'original {i}th matrix', temp_x)
        # print(f'Generated {i}th matrix:\n', re_expert_matrix)
        re_expert_matrix_ci = MatrixInformationCalculation().calculat_matrix_ci(re_expert_matrix,
                                                                                re_expert_consistent_matrix)
        print("re_expert_matrix_ci:", re_expert_matrix_ci, "\n")

    return re_expert_matrix_iter




def main():
    """Initialize the parameters and define the model"""
    matrix_order = Order
    r = matrix_order
    vector_size = int(0.5 * (r) * (r - 1))
    latent_size = vector_size  # The latent size of encoder and decoder
    input_matrix_size = input_consistentmatrix_size = vector_size  # The size of input and output data
    model = CVAE(input_matrix_size, input_consistentmatrix_size, latent_size, Cardinal)
    """Load the training and validate data set"""
    path1 = "./Individual_data"
    dataset_valid = MatrixSetLoader().read_matrix_set_from_excel(path1)
    path2 = "./Expert_data"
    expert_set = MatrixSetLoader().read_matrix_set_from_excel(path2)
    #train_consistentmatrix = MatrixSetLoader().calculation_consistency_matrix_iter(dataset_train)
    #valid_consistentmatrix = MatrixSetLoader().calculation_consistency_matrix_iter(dataset_valid)
    length_matrix_set = len(dataset_valid)
    model.load_state_dict(torch.load("./Discrete HCVAE_model_save/HCVAE_Attn_Model_Refine_2e_5_R1.pth"))
    model.eval()
    re_consistent_matrix_iter = valid(model, dataset_valid, expert_set, matrix_order)

    consistent_matrix_iter = np.zeros((length_matrix_set, matrix_order, matrix_order))

    cclCRP = CongcliConensusReachProcess(0.87, 0.8)

    for i in range(length_matrix_set):
        consistent_matrix_iter[i] = cclCRP.matrix_normalize(re_consistent_matrix_iter[i], matrix_order)

    final_consensus_matrix = cclCRP.matrix_set_CRP(consistent_matrix_iter)

    ccl_analysis = MatrixSetComparisonAnalysis()

    ccl_analysis.comparison_results_obtained(consistent_matrix_iter, final_consensus_matrix, 'CongcLi')


if __name__ == '__main__':
    main()
    print("the end")

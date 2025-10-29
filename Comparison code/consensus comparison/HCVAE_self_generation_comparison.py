import math
from typing import Union

import torch.utils.data
from class_HCVAE_Attn_R import CVAE
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from Self_attention_generation import MatrixSetConsensusCalculation, MatrixInformationCalculation
from Self_attention_generation import SelfAttentionWithOptimize
from get_order import *
from zhangs_method import get_final_order

Length = 101
Order = 8
Cardinal = 8
lr = 1e-5  # learning rate
train_time = 2000


def linguistic_matrix_translation(matrix):

    matrix_order = len(matrix)

    linguistic_matrix = np.zeros((matrix_order, matrix_order))

    for i in range(matrix_order):
        for j in range(matrix_order):
            linguistic_matrix[i, j] = matrix_order/2 + 2*np.log(matrix[i, j])/np.log(2)
    return linguistic_matrix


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
        matrix = matrix.numpy()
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



    def consistent_comparison_results_obtained(self, matrix_set, original_matrix_set, name):
        #print(f' consensus_matrix', consensus_matrix)
        matrix_number = len(matrix_set)
        file_name = f"./comparison_result/{name}_CI_set_comparison_differences.csv"
        # print(f'file_name', file_name)
        with open(file_name, 'w', newline='', encoding='utf-8') as csvfile:
            csvfile.write("No.,  value_difference,  order difference, matrix difference, \n")
            for i in range(matrix_number):
                matrix = matrix_set[i]
                org_matrix = torch.tensor(original_matrix_set[i])
                ranking_values, rankings = self.matrix_metric_calculation(matrix)
                org_ranking_values, org_rankings = self.matrix_metric_calculation(org_matrix)
                ranking_value_difference, ranking_difference, matrix_difference = \
                    self.calculation_comparison_differences(ranking_values, org_ranking_values, rankings,
                                                            org_rankings, matrix, org_matrix)
                # print(f"ranking_differences", i, ranking_value_differences[i], ranking_differences[i])
                str_No = str(i)
                str_value_difference = str(ranking_value_difference)
                str_ranking_difference = str(ranking_difference)
                str_matrix_difference = str(matrix_difference)
                write_row = str_No + ',' + str_value_difference + ',' + str_ranking_difference + ',' \
                            + str_matrix_difference
                csvfile.write(write_row)
                csvfile.write('\n')


def zhnags_comparison_results(matrix_set, consensus_order):
    matrix_number = len(matrix_set)
    comparison = MatrixSetComparisonAnalysis()

    file_name = f"./comparison_result/zhangs_comparison_differences.csv"
    with open(file_name, 'w', newline='', encoding='utf-8') as csvfile:
        csvfile.write("No.,  order difference, \n")
        for i in range(matrix_number):
            matrix = matrix_set[i]
            ranking_values, ranking = comparison.matrix_metric_calculation(matrix)
            ranking_difference = comparison.order_difference_calculation(ranking, consensus_order)
            str_No = str(i)
            str_matrix_difference = str(ranking_difference)
            write_row = str_No + ',' + str_matrix_difference
            csvfile.write(write_row)
            csvfile.write('\n')



"""Define the validation process of the Discrete HCVAE"""


def valid(model, valid_rawmatrix, expert_set, matrix_order):
    model.eval()
    matrix_valid = valid_rawmatrix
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
        re_expert_matrix_ci = MatrixInformationCalculation().calculat_matrix_ci(re_expert_matrix,
                                                                                re_expert_consistent_matrix)
        print(f'Generated {i}th matrix:\n', re_expert_matrix)
        print("re_expert_matrix_ci:", re_expert_matrix_ci, "\n")
        savefile_ci = 'res_CI/'
        file_name_1 = savefile_ci + 'original matrix CI.csv'
        with open(file_name_1, "a") as df_1:
            df_1.write(str(temp_x_ci))
            df_1.write("\n")
        file_name_2 = savefile_ci + 'Discrete HCVAE generating matrix CI.csv'
        with open(file_name_2, "a") as df_2:
            df_2.write(str(re_expert_matrix_ci))
            df_2.write("\n")
        # print(f'epoch:{i}|ValidLoss: ', valid_loss / (matrix_number))
    df_1.close()
    df_2.close()
    return re_expert_matrix_iter



def average_of_vector_set(vector_set):
    vector_set_average = vector_set[0]
    vector_set_length = len(vector_set)
    for i in range(1, vector_set_length):
        vector_set_average += vector_set[i]
    vector_set_average = vector_set_average/vector_set_length
    return vector_set_average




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
    dataset_train = dataset_valid = MatrixSetLoader().read_matrix_set_from_excel(path1)
    path2 = "./Expert_data"
    expert_set = MatrixSetLoader().read_matrix_set_from_excel(path2)
    #train_consistentmatrix = MatrixSetLoader().calculation_consistency_matrix_iter(dataset_train)
    #valid_consistentmatrix = MatrixSetLoader().calculation_consistency_matrix_iter(dataset_valid)
    length_valid = len(dataset_valid)
    model.load_state_dict(torch.load("./Discrete HCVAE_model_save/HCVAE_Attn_Model_Refine_200_2e_5_P1.pth"))
    model.eval()
    re_consistent_matrix_iter = valid(model, dataset_valid, expert_set, matrix_order)
    re_consistent_matrix_iter_tmp = re_consistent_matrix_iter


    """Calculation of the consensus matrix with optimal computation to combination of matrix without
     the clustering"""

    consensus_matrix_with_optimal_attention, generating_matrix_no_clustering = MatrixSetConsensusCalculation(). \
        consensus_matrix_with_optimal_attention(re_consistent_matrix_iter, matrix_order)


    """Calculation of the consensus matrix with optimal computation to combination of matrix with
         the clustering"""
    cluster_number = 5
    final_consensus_matrix_optimal_attention, generating_matrix_with_clustering = MatrixSetConsensusCalculation(). \
        final_matrix_calculation_optimize_attention(re_consistent_matrix_iter, matrix_order, cluster_number)


    comparing_prop_cs = MatrixSetComparisonAnalysis()

    comparing_prop_cs.consistent_comparison_results_obtained(re_consistent_matrix_iter,
                                                             dataset_train, "proposed")
    comparing_prop_cs.comparison_results_obtained(re_consistent_matrix_iter,
                                                  consensus_matrix_with_optimal_attention, "proposed")

    #print(f're_consistent_matrix_iter', re_consistent_matrix_iter)

    zhangs_probs, zhangs_orders, zhangs_prob_list = get_final_order(re_consistent_matrix_iter_tmp)

    zhangs_ranking = [order - 1 for order in zhangs_orders]

    print(f'zhangs_ranking', zhangs_ranking)

    zhnags_comparison_results(re_consistent_matrix_iter, zhangs_ranking)



if __name__ == '__main__':
    main()
    print("the end")

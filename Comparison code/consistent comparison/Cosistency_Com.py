import os

import csv
import torch

import numpy as np

from HCVAE_Attn_Generation import MatrixInformationCalculation
from HCVAE_Attn_Generation import MatrixSetLoader

from class_HCVAE_Attn_R import CVAE

Order = 8

Cardinal = 8

def find_nearest_one(matrix, matrix_set):
    temp_x = matrix # .detach().numpy()
    matrix_number = len(matrix_set)
    distance_iter = torch.zeros(matrix_number)
    for i in range(matrix_number):
        distance_iter[i] = torch.tensor(np.linalg.norm(temp_x - matrix_set[i].detach().numpy()))
    min_index = distance_iter.argmin()
    nearest_x = matrix_set[min_index]
    return nearest_x

def original_matrix_translation(matrix):

    matrix_order = len(matrix)

    translated_matrix = np.zeros((matrix_order, matrix_order))

    for i in range(matrix_order):
        for j in range(matrix_order):
            translated_matrix[i, j] = np.power(np.sqrt(2), matrix[i, j] - matrix_order/2)
    return translated_matrix


def order_difference_calculation(original_order_serial, order_serial):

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


class ConsistencyComparison(object):

    def read_transform_matrix(self, path, col_order):

        vector_values = []
        directory = path
        # Iterate Through all files and folds in the given fold
        for filename in os.listdir(directory):
            # Check if the file is a .TXT file.
            if filename.endswith('.txt'):
                # Construct the full path of the file.
                file_path = os.path.join(directory, filename)

                # Open the file and process it
                try:
                    with open(file_path, 'r', encoding='utf-8') as file:

                        print(f"The file is being processed: {filename}")

                        column_index = col_order  # Suppose we know that the second column is separated by a single
                        # space (this may need adjustment).
                        split_index = 1
                        column_values = []
                        for line in file:
                            parts = line.split(maxsplit=split_index)  # Only split the part before the target column.
                            if len(parts) > split_index:
                                column_values.append(parts[column_index].strip())  # Remove possible trailing spaces
                        # number_element = len(column_values)
                        # print(f'number_element', number_element)
                        #if col_order == 0:
                        print(column_values)
                except Exception as e:
                    print(f"Proposing the {filename} leads to the error: {e}")
            vector_values.append(column_values)
        print("All .TXT files have been processed.")
        return vector_values

    def vertor_to_matrix(self, vector_values):

        matrix_number = len(vector_values)

        matrix_set = np.zeros((matrix_number, Order, Order))
        matrix = np.zeros((Order, Order))

        for i in range(matrix_number):
            matrix_values = vector_values[i]
            for k in range(Order):
                for m in range(Order):
                    matrix[k, m] = float(matrix_values[k * Order + m])
            matrix_set[i] = matrix
        return matrix_set


    def comparison_metric_calculation(self, original_matrix_set, matrix_set):

        matrix_shape = matrix_set.shape

        matrix_number = matrix_shape[0]

        matrix_order = matrix_shape[1]

        original_ranking_values = np.zeros((matrix_number, matrix_order))

        ranking_values = np.zeros((matrix_number, matrix_order))

        original_rankings = np.zeros((matrix_number, matrix_order))

        rankings = np.zeros((matrix_number, matrix_order))

        for i in range(matrix_number):
            original_matrix = original_matrix_translation(original_matrix_set[i])
            matrix = matrix_set[i]
            #print(f'original_matrix shape', original_matrix.shape)
            tmp_original_ranking_values = np.zeros(matrix_order)
            tmp_ranking_values = np.zeros(matrix_order)

            sum_of_original = 0
            sum_of_translate = 0
            for j in range(matrix_order):
                # print(f'original_matrix[j]', original_matrix[j])
                # print(f'matrix[j]', matrix[j])
                x = original_matrix[j]
                y = matrix[j]
                tmp_original_ranking_values[j] = np.prod(x)**(1/matrix_order)
                tmp_ranking_values[j] = np.sum(y) * (1 / matrix_order)
                sum_of_original += tmp_original_ranking_values[j]
                sum_of_translate += tmp_ranking_values[j]
            for k in range(matrix_order):
                tmp_original_ranking_values[k] = tmp_original_ranking_values[k] / sum_of_original
                tmp_ranking_values[k] = tmp_ranking_values[k] / sum_of_translate

            tmp_original_orders = np.argsort(tmp_original_ranking_values)[::-1]
            tmp_orders = np.argsort(tmp_ranking_values)[::-1]
            original_ranking_values[i] = tmp_original_ranking_values
            ranking_values[i] = tmp_ranking_values
            original_rankings[i] = tmp_original_orders
            rankings[i] = tmp_orders
            print(f'=============================================')
            print(f'original_ranking_values', i, original_ranking_values[i])
            print(f'ranking_values', i, ranking_values[i])
            print(f'original_rankings', i, original_rankings[i])
            print(f'ranking', i, rankings[i])

        return original_ranking_values, ranking_values, original_rankings, rankings




    def comparison_metric_calculation_prop(self, original_matrix_set, matrix_set):

        matrix_shape = matrix_set.shape

        matrix_number = matrix_shape[0]

        matrix_order = matrix_shape[1]

        original_ranking_values = np.zeros((matrix_number, matrix_order))

        ranking_values = np.zeros((matrix_number, matrix_order))

        original_rankings = np.zeros((matrix_number, matrix_order))

        rankings = np.zeros((matrix_number, matrix_order))

        for i in range(matrix_number):
            original_matrix = original_matrix_set[i]
            matrix = matrix_set[i]
            #print(f'original_matrix shape', original_matrix.shape)
            tmp_original_ranking_values = np.zeros(matrix_order)
            tmp_ranking_values = np.zeros(matrix_order)

            sum_of_original = 0
            sum_of_translate = 0
            for j in range(matrix_order):
                # print(f'original_matrix[j]', original_matrix[j])
                # print(f'matrix[j]', matrix[j])
                x = original_matrix[j]
                y = matrix[j]
                tmp_original_ranking_values[j] = np.prod(x)**(1/matrix_order)
                tmp_ranking_values[j] = np.prod(y) ** (1 / matrix_order)
                sum_of_original += tmp_original_ranking_values[j]
                sum_of_translate += tmp_ranking_values[j]
            for k in range(matrix_order):
                tmp_original_ranking_values[k] = tmp_original_ranking_values[k] / sum_of_original
                tmp_ranking_values[k] = tmp_ranking_values[k] / sum_of_translate

            tmp_original_orders = np.argsort(tmp_original_ranking_values)[::-1]
            tmp_orders = np.argsort(tmp_ranking_values)[::-1]
            original_ranking_values[i] = tmp_original_ranking_values
            ranking_values[i] = tmp_ranking_values
            original_rankings[i] = tmp_original_orders
            rankings[i] = tmp_orders
            print(f'=============================================')
            print(f'original_ranking_values', i, original_ranking_values[i])
            print(f'ranking_values', i, ranking_values[i])
            print(f'original_rankings', i, original_rankings[i])
            print(f'ranking', i, rankings[i])

        return original_ranking_values, ranking_values, original_rankings, rankings



    def comparison_metric_calculation_zbw(self, original_matrix_set, matrix_set):

        matrix_shape = matrix_set.shape

        matrix_number = matrix_shape[0]

        matrix_order = matrix_shape[1]

        original_ranking_values = np.zeros((matrix_number, matrix_order))

        ranking_values = np.zeros((matrix_number, matrix_order))

        original_rankings = np.zeros((matrix_number, matrix_order))

        rankings = np.zeros((matrix_number, matrix_order))

        for i in range(matrix_number):
            original_matrix = original_matrix_translation(original_matrix_set[i])
            matrix = matrix_set[i]
            #print(f'original_matrix shape', original_matrix.shape)
            tmp_original_ranking_values = np.zeros(matrix_order)
            tmp_ranking_values = np.zeros(matrix_order)

            sum_of_original = 0
            sum_of_translate = 0
            for j in range(matrix_order):
                # print(f'original_matrix[j]', original_matrix[j])
                # print(f'matrix[j]', matrix[j])
                x = original_matrix[j]
                y = matrix[j]
                tmp_original_ranking_values[j] = np.sum(x)*(1/matrix_order)
                tmp_ranking_values[j] = np.sum(y) * (1 / matrix_order)
                sum_of_original += tmp_original_ranking_values[j]
                sum_of_translate += tmp_ranking_values[j]
            for k in range(matrix_order):
                tmp_original_ranking_values[k] = tmp_original_ranking_values[k] / sum_of_original
                tmp_ranking_values[k] = tmp_ranking_values[k] / sum_of_translate

            tmp_original_orders = np.argsort(tmp_original_ranking_values)[::-1]
            tmp_orders = np.argsort(tmp_ranking_values)[::-1]
            original_ranking_values[i] = tmp_original_ranking_values
            ranking_values[i] = tmp_ranking_values
            original_rankings[i] = tmp_original_orders
            rankings[i] = tmp_orders
            print(f'=============================================')
            print(f'original_ranking_values', i, original_ranking_values[i])
            print(f'ranking_values', i, ranking_values[i])
            print(f'original_rankings', i, original_rankings[i])
            print(f'ranking', i, rankings[i])

        return original_ranking_values, ranking_values, original_rankings, rankings




    def calculation_comparison_differences(self, original_ranking_values, ranking_values, original_rankings, rankings):
        matrix_number = len(original_ranking_values)
        matrix_order = len(original_ranking_values[0])
        ranking_value_differences = np.zeros(matrix_number)
        ranking_differences = np.zeros(matrix_number)
        for i in range(matrix_number):
            tmp_value_difference = 0
            for j in range(matrix_order):
                tmp_value_difference += np.power(original_ranking_values[i, j] - ranking_values[i, j], 2)
            ranking_value_differences[i] = np.sqrt(tmp_value_difference)
            ranking_differences[i] = order_difference_calculation(original_rankings[i], rankings[i])
            #print(f"ranking_differences", i, ranking_value_differences[i], ranking_differences[i])
        return ranking_value_differences, ranking_differences

    def comparison_differences_save(self, ranking_value_differences, ranking_differences, name):

        data_number = len(ranking_value_differences)

        file_name = f"./comparison_result/{name}_comparison_differences.csv"
        # print(f'file_name', file_name)

        with open(file_name, 'w', newline='', encoding='utf-8') as csvfile:
            csvfile.write("No.,  value_difference,  order difference, \n")
            # Iterate through the data and write it to a CSV file.
            for i in range(data_number):
                # print(f"ranking_differences", i, ranking_value_differences[i], ranking_differences[i])
                str_No = str(i)
                str_value_difference = str(ranking_value_differences[i])
                str_ranking_difference = str(ranking_differences[i])
                write_row = str_No + ',' + str_value_difference + ',' + str_ranking_difference
                csvfile.write(write_row)
                csvfile.write('\n')


def comparison_results_obtain(name, path):

    comparison_name = name
    comparison_object = ConsistencyComparison()
    vector_values = comparison_object.read_transform_matrix(path, 1)

    original_vector_values = comparison_object.read_transform_matrix(path, 0)

    # matrix_number = len(vector_values)

    matrix_set = comparison_object.vertor_to_matrix(vector_values)

    original_matrix_set = comparison_object.vertor_to_matrix(original_vector_values)

    original_ranking_values, ranking_values, original_rankings, rankings \
        = comparison_object.comparison_metric_calculation(original_matrix_set, matrix_set)

    ranking_value_differences, ranking_differences = comparison_object. \
        calculation_comparison_differences(original_ranking_values, ranking_values,
                                           original_rankings, rankings)

    comparison_object.comparison_differences_save(ranking_value_differences,
                                                  ranking_differences, comparison_name)


def comparison_results_obtain_zbw(name, path):

    comparison_name = name
    comparison_object = ConsistencyComparison()
    vector_values = comparison_object.read_transform_matrix(path, 1)

    original_vector_values = comparison_object.read_transform_matrix(path, 0)

    # matrix_number = len(vector_values)

    matrix_set = comparison_object.vertor_to_matrix(vector_values)

    original_matrix_set = comparison_object.vertor_to_matrix(original_vector_values)

    original_ranking_values, ranking_values, original_rankings, rankings \
        = comparison_object.comparison_metric_calculation_zbw(original_matrix_set, matrix_set)

    ranking_value_differences, ranking_differences = comparison_object. \
        calculation_comparison_differences(original_ranking_values, ranking_values,
                                           original_rankings, rankings)

    comparison_object.comparison_differences_save(ranking_value_differences,
                                                  ranking_differences, comparison_name)



def average_of_vector_set(vector_set):
    vector_set_average = vector_set[0]
    vector_set_length = len(vector_set)
    for i in range(1, vector_set_length):
        vector_set_average += vector_set[i]
    vector_set_average = vector_set_average/vector_set_length
    return vector_set_average

def comparison_results_DHCVAE(name, path):
    comparison_object = ConsistencyComparison()
    original_vector_values = comparison_object.read_transform_matrix(path, 0)
    read_original_matrix_set = comparison_object.vertor_to_matrix(original_vector_values)
    matrix_number = len(read_original_matrix_set)
    matrix_order = len(read_original_matrix_set[0])
    original_matrix_set = np.zeros((matrix_number, matrix_order, matrix_order))
    path2 = "./Expert_data"
    expert_set = MatrixSetLoader().read_matrix_set_from_excel(path2)
    for i in range(matrix_number):
        original_matrix_set[i] = original_matrix_translation(read_original_matrix_set[i])
    r = matrix_order
    vector_size = int(0.5 * (r) * (r - 1))
    input_matrix_size = input_consistentmatrix_size = latent_size = vector_size
    model = CVAE(input_matrix_size, input_consistentmatrix_size, latent_size, Cardinal)
    model.load_state_dict(torch.load("./Discrete HCVAE_model_save/HCVAE_Attn_Model_Refine_200_2e_5_P1.pth"))
    model.eval()
    re_matrix_iter = np.zeros((matrix_number, matrix_order, matrix_order))
    for i in range(0, matrix_number):
        temp_x = original_matrix_set[i]
        temp_v = find_nearest_one(temp_x, expert_set)
        temp_y = MatrixInformationCalculation().calculat_matrix_consistent(temp_x, matrix_order)
        temp_x_ci = MatrixInformationCalculation().calculat_matrix_ci(temp_x, temp_y)
        print("temp_x_ci:", temp_x_ci, "\n")
        normal_x = MatrixInformationCalculation().matrix_normalize(temp_x, matrix_order)
        normal_y = MatrixInformationCalculation().matrix_normalize(temp_y, matrix_order)
        normal_v = MatrixInformationCalculation().matrix_normalize(temp_v, matrix_order)
        x = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_x, matrix_order)
        y = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_y, matrix_order)
        v = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_v, matrix_order)
        re_matrices_set = []
        for k in range(1):
            ge_matrices, mu_e, mu_d, sigma, attn_list = model(x, v, y)
            re_matrices_set.append(ge_matrices)
        re_matrixs = average_of_vector_set(re_matrices_set)
        re_matrixs_len = len(re_matrixs)
        rv_matrixs = MatrixInformationCalculation().reverse_normalize_vector(re_matrixs, matrix_order)
        re_expert_matrix = MatrixInformationCalculation().uptriangle_vector_to_rematrix(rv_matrixs, re_matrixs_len,
                                                                                        matrix_order)
        #re_expert_matrix = MatrixInformationCalculation().matrix_normalize(re_expert_matrix_tmp)
        # re_expert_consistent_matrix = MatrixInformationCalculation().calculat_matrix_consistent(re_expert_matrix,
        #                                                                                         matrix_order)
        re_matrix_iter[i] = re_expert_matrix.numpy()
    original_ranking_values, ranking_values, original_rankings, rankings \
        = comparison_object.comparison_metric_calculation_prop(original_matrix_set, re_matrix_iter)

    ranking_value_differences, ranking_differences = comparison_object. \
        calculation_comparison_differences(original_ranking_values, ranking_values, original_rankings, rankings)

    comparison_object.comparison_differences_save(ranking_value_differences,
                                                  ranking_differences, name)





def main():
    path_ccl = './results_ccl'
    name1 = 'congcli'
    comparison_results_obtain(name1, path_ccl)

    name2 = 'zhanghs'
    comparison_results_DHCVAE(name2, path_ccl)

    name3 = 'zhibinwu'
    path_zbw = './results_zbw'
    comparison_results_obtain_zbw(name3, path_zbw)


if __name__ == '__main__':
    main()
    print("the end")




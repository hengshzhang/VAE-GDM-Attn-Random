import numpy as np
import torch.utils.data
from class_HCVAE_Attn_R import CVAE
import torch
from torch import optim
from HCVAE_Attn_Generation import MatrixInformationCalculation
from pathlib import Path
import pandas as pd
import csv
import time

Length = 101
Order = 7
Cardinal = 6
lr = 1e-5  # learning rate
train_time = 1000
refine_time = 500


def find_nearest_one(matrix, matrix_set):
    temp_x = matrix.detach().numpy()
    matrix_number = len(matrix_set)
    distance_iter = torch.zeros(matrix_number)
    for i in range(matrix_number):
        distance_iter[i] = torch.tensor(np.linalg.norm(temp_x - matrix_set[i].detach().numpy()))
    min_index = distance_iter.argmin()
    nearest_x = matrix_set[min_index]
    return nearest_x


class RandomMatrixGeneration(object):


    def matrix_to_uptringle_vector(self, matrix, order):
        temp_matrix = matrix
        r = order
        vector_size = int(0.5 * (r) * (r - 1))
        # print(vector_size)
        uptringle_vector = np.zeros(vector_size)
        k = 0
        for i in range(0, r - 1):
            for j in range(i + 1, r):
                uptringle_vector[k] = temp_matrix[i][j]
                k += 1
        return uptringle_vector


    def uptriangle_vector_to_rematrix(self, vector, vector_size, order, cardinal):
        uptriangle_vector = vector
        l = vector_size
        n = order
        re_matrix = np.zeros((n, n))
        k = 0
        for i in range(0, n - 1):
            for j in range(i + 1, n):
                if k >= l: break
                re_matrix[i][j] = uptriangle_vector[k]
                re_matrix[j][i] = cardinal - re_matrix[i][j]
                k += 1
            re_matrix[i][i] = int(cardinal/2)
        re_matrix[n - 1][n - 1] = int(cardinal/2)
        return re_matrix

    def random_matrix_set_generation(self, matrix_number, matrix_order, term_cardinal, seed):
        card = term_cardinal
        # max_change = int(card/2) - 1
        generation_number = matrix_number
        random_matrix_set = np.zeros((generation_number, matrix_order, matrix_order))
        matrix_set = torch.zeros(generation_number, matrix_order, matrix_order)

        np.random.seed(seed)
        vector_length = int(0.5 * matrix_order * (matrix_order-1))
        variant = np.zeros(vector_length)
        for k in range(generation_number):
            for j in range(vector_length):
                variant[j] = np.random.randint(0, term_cardinal-1)
            # variant = np.clip(base_vector + change, 0, term_cardinal-1).astype(int)
            matrix = self.uptriangle_vector_to_rematrix(variant, vector_length, matrix_order, term_cardinal)
            random_matrix_set[k] = matrix

        for i in range(generation_number):
            matrix_trs = torch.zeros(matrix_order, matrix_order)
            random_matrix = random_matrix_set[i]
            print(f'The random_matrix_generation \n', random_matrix)
            for k in range(matrix_order):
                for p in range(matrix_order):
                    matrix_trs[k, p] = torch.tensor(pow(np.sqrt(1.99), random_matrix[k, p] - card / 2))
            matrix_set[i] = matrix_trs
        return matrix_set

    def random_exp_matrix_generation(self, base_matrix_set, matrix_order, term_cardinal, seed):
        card = term_cardinal
        max_change = int(card/2) - 2
        seed_number = len(base_matrix_set)
        generation_number = seed_number
        random_matrix_set = np.zeros((generation_number, matrix_order, matrix_order))
        matrix_set = torch.zeros(generation_number, matrix_order, matrix_order)

        np.random.seed(seed)
        for i in range(seed_number):
            base_vector = self.matrix_to_uptringle_vector(base_matrix_set[i], matrix_order)
            vector_length = np.size(base_vector, 0)
            change = np.random.randint(-max_change, max_change, size=vector_length)
            variant = np.clip(base_vector + change, 0, term_cardinal-1).astype(int)
            matrix = self.uptriangle_vector_to_rematrix(variant, vector_length, matrix_order, term_cardinal)
            random_matrix_set[i] = matrix

        for i in range(generation_number):
            matrix_trs = torch.zeros(matrix_order, matrix_order)
            random_matrix = random_matrix_set[i]
            print(f'The random_exp_matrix_generation \n', random_matrix)
            for k in range(matrix_order):
                for p in range(matrix_order):
                    matrix_trs[k, p] = torch.tensor(pow(np.sqrt(1.99), random_matrix[k, p] - card / 2))
            matrix_set[i] = matrix_trs
        return matrix_set


"""Define the training process of the discrete HCVAE"""


def train(model, train_matrix, expert_set, matrix_order, epochs):
    learning_rate = lr
    model_train = model
    model_train.train()
    model_train.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model_train.zero_grad()
    dataset_train = train_matrix
    matrix_number = len(dataset_train)
    r = int(0.5 * (matrix_order - 1) * matrix_order)
    x = torch.zeros(matrix_number, r)
    y = torch.zeros(matrix_number, r)
    v = torch.zeros(matrix_number, r)
    for i in range(0, matrix_number):
        temp_x = dataset_train[i]
        find_v = find_nearest_one(temp_x, expert_set)
        temp_v = MatrixInformationCalculation().calculat_matrix_consistent(find_v, matrix_order)
        temp_y = MatrixInformationCalculation().calculat_matrix_consistent(temp_x, matrix_order)
        normal_x = MatrixInformationCalculation().matrix_normalize(temp_x, matrix_order)
        normal_v = MatrixInformationCalculation().matrix_normalize(temp_v, matrix_order)
        normal_y = MatrixInformationCalculation().matrix_normalize(temp_y, matrix_order)
        x[i] = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_x, matrix_order)
        y[i] = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_y, matrix_order)
        v[i] = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_v, matrix_order)
    total_start = time.time()
    stop_count = 0
    for epoch in range(epochs):
        train_loss = 0
        for i in range(0, matrix_number):
            re_matrices, mu_e, mu_d, sigma, attn_list = model_train(x[i], v[i], y[i])
            # re_matrices_len = len(re_matrixs)
            # rv_matrices = MatrixInformationCalculation().reverse_normalize_vector(re_matrixs, 8)
            # re_expert_matrix = MatrixInformationCalculation().uptriangle_vector_to_rematrix(rv_matrixs, re_matrixs_len, matrix_order)
            loss, kl_loss_u, attn_loss = model.loss_function(re_matrices, x[i], mu_e, mu_d, sigma, attn_list, y[i])
            loss.backward()
            model_train.optimizer.step()
            # 记录总损失
            model_train.zero_grad()
            train_loss += loss.item()
            # print(f'epoch:{i}|TrainLoss: ', train_loss / len(dataset_train))
        print(f'The {epoch} train_loss, kl_loss_u:', train_loss, kl_loss_u)
        if kl_loss_u <= 0.01:
            stop_count += 1
            if stop_count >= 100:
                break
    total_time = time.time() - total_start
    print(f"Total training time: {total_time:.4f}s")



"""Define the validation process of the Discrete HCVAE"""


def valid(model, valid_matrix, expert_set, matrix_order):
    model.eval()
    matrix_valid = valid_matrix
    valid_loss = 0
    matrix_number = len(matrix_valid)
    re_expert_matrix_iter = torch.zeros(matrix_number, matrix_order, matrix_order)
    gen_no_index = []
    for i in range(0, matrix_number):
        temp_x = matrix_valid[i]
        temp_v = find_nearest_one(temp_x, expert_set)
        # temp_v = MatrixInformationCalculation().calculat_matrix_consistent(find_v, matrix_order)
        temp_y = MatrixInformationCalculation().calculat_matrix_consistent(temp_x, matrix_order)
        temp_x_ci = MatrixInformationCalculation().calculat_matrix_ci(temp_x, temp_y)
        print("temp_x_ci:", temp_x_ci, "\n")
        normal_x = MatrixInformationCalculation().matrix_normalize(temp_x, matrix_order)
        normal_y = MatrixInformationCalculation().matrix_normalize(temp_y, matrix_order)
        normal_v = MatrixInformationCalculation().matrix_normalize(temp_v, matrix_order)
        x = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_x, matrix_order)
        y = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_y, matrix_order)
        v = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_v, matrix_order)
        # v = 0.5 * (y + v)
        re_matrices_set = []
        if i < 30 and temp_x_ci < 0.05:
            gen_no_index.append(i)
            re_expert_matrix_iter[i] = temp_x
        else:
            # for k in range(100):
            re_matrices, mu_e, mu_d, sigma, attn_list = model(x, v, y)
            #     re_matrices_set.append(ge_matrices)
            # re_matrices = average_of_vector_set(re_matrices_set)
            re_matrices_len = len(re_matrices)
            rv_matrices = MatrixInformationCalculation().reverse_normalize_vector(re_matrices, matrix_order)
            re_expert_matrix = MatrixInformationCalculation(). \
                uptriangle_vector_to_rematrix(rv_matrices, re_matrices_len, matrix_order)
            re_expert_matrix_iter[i] = re_expert_matrix
        re_expert_consistent_matrix = MatrixInformationCalculation(). \
            calculat_matrix_consistent(re_expert_matrix_iter[i], matrix_order)
        print(f'Generated {i}th matrix:\n', re_expert_matrix_iter[i])
        re_expert_matrix_ci = MatrixInformationCalculation(). \
            calculat_matrix_ci(re_expert_matrix_iter[i], re_expert_consistent_matrix)
        # print(f'The re_expert_consistent_matrix is:\n', re_expert_consistent_matrix)
        print("re_expert_matrix_ci:", re_expert_matrix_ci, "\n")
        # loss = model.loss_function(re_matrices, x, mu_e, mu_d, sigma, attn_list, y)
        # valid_loss += loss.item()
        # gen_matrix_distance = np.linalg.norm(temp_v.detach().numpy() - re_expert_matrix_iter[i].detach().numpy())
        # org_matrix_distance = np.linalg.norm(temp_v.detach().numpy() - temp_x.detach().numpy())
        save_file_ci = 'res_CI/'
        file_name_1 = save_file_ci + 'original matrix CI_200_7_6.csv'
        with open(file_name_1, "a") as df_1:
            df_1.write(str(temp_x_ci))
            df_1.write("\n")
        file_name_2 = save_file_ci + 'Discrete HCVAE generating matrix CI_200_7_6.csv'
        with open(file_name_2, "a") as df_2:
            df_2.write(str(re_expert_matrix_ci))
            df_2.write("\n")
    df_1.close()
    df_2.close()
    return re_expert_matrix_iter

def read_matrix_from_excel(path):
    matrix_set = []
    # data_length = Length + 1
    folder = Path(path)
    for file in folder.glob("*.xls"):
        file_path = path + "/" + file.name
        temp_matrix = pd.read_excel(file_path, header=None, skiprows=3, usecols="E:L", nrows=8)
        matrix_set.append(np.array(temp_matrix))
    return matrix_set



def matrix_set_save(matrix_iter, path):
    length_iter = len(matrix_iter)
    for i in range(length_iter):
        matrix = matrix_iter[i]
        if not isinstance(matrix, np.ndarray):
            matrix = np.asarray(matrix)
        rows, cols = matrix.shape
        file_name = f"{path}/consistent_{i}.csv"
        with open(file_name, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([rows, cols])
            writer.writerows(matrix)
        file.close()



def main():
    """Load the training and validate data set"""
    # path1 = "./Individual_data"
    # dataset_train = dataset_valid = MatrixSetLoader().read_matrix_set_from_excel(path1)
    path = "./Expert_data"
    expert_set = read_matrix_from_excel(path)
    matrix_order = Order
    num_expert_set = RandomMatrixGeneration().random_exp_matrix_generation(expert_set, matrix_order, Cardinal, 123)
    dataset_train = RandomMatrixGeneration().random_matrix_set_generation(200, matrix_order, Cardinal, 456)
    dataset_valid = RandomMatrixGeneration().random_matrix_set_generation(50, matrix_order, Cardinal, 789)
    dataset_valid = torch.cat([num_expert_set, dataset_valid], dim=0)
    dataset_train = torch.cat([num_expert_set, dataset_train], dim=0)
    """Initialize the parameters and define the model"""
    r = matrix_order
    vector_size = int(0.5 * r * (r - 1))
    latent_size = vector_size  # The latent size of encoder and decoder
    input_matrix_size = input_consistent_matrix_size = vector_size  # The size of input and output data
    model = CVAE(input_matrix_size, input_consistent_matrix_size, latent_size, Cardinal)


    # num_expert_set = num_matrix_set_obtain(expert_set)
    # train_consistentmatrix = MatrixSetLoader().calculation_consistency_matrix_iter(dataset_train)
    # valid_consistentmatrix = MatrixSetLoader().calculation_consistency_matrix_iter(dataset_valid)
    """Training the model and utilizing the model"""
    # epochs = train_time
    # for epoch in range(epochs):
    train(model, dataset_train, num_expert_set, matrix_order, train_time)
    torch.save(model.state_dict(), "./Discrete HCVAE_model_save/HCVAE_Attn_Model_random_200_7_6.pth")
    train(model, dataset_valid, num_expert_set, matrix_order, refine_time)
    re_consistent_matrix_iter = valid(model, dataset_valid, num_expert_set, matrix_order)

    """Analysis the obtaining order changes between the generate matrix and original matrix"""
    length_valid = len(dataset_valid)
    for k in range(length_valid):
        print(f'The {k} th order_analysis results:')
        MatrixInformationCalculation(). \
            order_analysis_to_expert_matrix_generation(dataset_valid[k], re_consistent_matrix_iter[k])

    path = "./consistency_random/200_7_6"
    matrix_set_save(re_consistent_matrix_iter, path)


if __name__ == '__main__':
    main()
    print("the end")

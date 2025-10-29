import numpy as np
import torch.utils.data
from torch import optim
from class_HCVAE_Attn_R import CVAE
import torch
import time
from HCVAE_Attn_Generation import MatrixInformationCalculation
from HCVAE_Attn_Generation import MatrixSetLoader
from pathlib import Path
import pandas as pd


Length = 101
Order = 8
Cardinal = 8
lr = 2e-6  # learning rate
train_time = 3000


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

    """The matrix is converted into the up_triangular vector"""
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


    """The up_triangular vector is converted into matrix"""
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


    """Random matrix generation with the seeds """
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



"""Define the training process of the Attn HCVAE"""

def train(model, train_matrix, expert_set, matrix_order):
    learning_rate = lr
    model_train = model
    model_train.train()
    model_train.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    model_train.zero_grad()
    dataset_train = train_matrix
    train_loss = 0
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
    stor_count = 0
    for epoch in range(train_time):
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
        print(f'The {epoch} train_loss, kl_loss_u, attn_loss:', train_loss, kl_loss_u, attn_loss)
        if kl_loss_u <= 0.01:
            stor_count += 1
            if stor_count >= 100:
                break
        # print(f'The {epoch} kl_loss, std_loss, kl_loss_t:', kl_loss, std_loss, kl_loss_t)
    total_time = time.time() - total_start
    print(f"Total training time: {total_time:.4f}s")


    """Define the validation process of the Discrete HCVAE"""



def valid(model, valid_matrix, expert_set, matrix_order):
    model.eval()
    matrix_valid = valid_matrix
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
        normal_y = MatrixInformationCalculation().matrix_normalize(temp_y, matrix_order)
        normal_v = MatrixInformationCalculation().matrix_normalize(temp_v, matrix_order)
        x = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_x, matrix_order)
        y = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_y, matrix_order)
        v = MatrixInformationCalculation().matrix_to_uptringle_vector(normal_v, matrix_order)
        # v = 0.5 * (v + y)
        re_matrixs, mu_e, mu_d, sigma, attn_list = model(x, v, y)
        re_matrixs_len = len(re_matrixs)
        rv_matrixs = MatrixInformationCalculation().reverse_normalize_vector(re_matrixs, matrix_order)
        re_expert_matrix = MatrixInformationCalculation().uptriangle_vector_to_rematrix(rv_matrixs, re_matrixs_len,
                                                                                        matrix_order)
        re_expert_consistent_matrix = MatrixInformationCalculation().calculat_matrix_consistent(re_expert_matrix,
                                                                                                matrix_order)
        re_expert_matrix_iter[i] = re_expert_matrix
        print(f'Generated {i}th matrix:\n', re_expert_matrix)
        re_expert_matrix_ci = MatrixInformationCalculation().calculat_matrix_ci(re_expert_matrix,
                                                                                re_expert_consistent_matrix)
        print("re_expert_matrix_ci:", re_expert_matrix_ci, "\n")
        loss = model.loss_function(re_matrixs, x, mu_e, mu_d, sigma, attn_list, y)
        # valid_loss += loss.item()
    # print(f'The epoch:{i}|ValidLoss: ', valid_loss / (matrix_number))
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


def main():
    """Load the training and validate data set"""
    path = "./Expert_data"
    expert_set = MatrixSetLoader().read_matrix_set_from_excel(path)
    matrix_order = np.size(expert_set[0], 0)
    dataset_train = RandomMatrixGeneration().random_matrix_set_generation(300, matrix_order, Cardinal, 456)
    dataset_valid = RandomMatrixGeneration().random_matrix_set_generation(50, matrix_order, Cardinal, 789)
    dataset_train = torch.cat([expert_set, dataset_train], dim=0)
    dataset_valid = torch.cat([expert_set, dataset_valid], dim=0)

    """Initialize the parameters and define the model"""
    r = matrix_order
    vector_size = int(0.5 * r * (r - 1))
    latent_size = vector_size  # The latent size of encoder and decoder
    input_matrix_size = input_consistent_matrix_size = vector_size  # The size of input and output data
    model = CVAE(input_matrix_size, input_consistent_matrix_size, latent_size, Cardinal)


    """Training the model and validating the model"""
    train(model, dataset_train, expert_set, matrix_order)
    torch.save(model.state_dict(), "./Discrete HCVAE_model_save/HCVAE_Attn_Modify_random_400_3000_1e_6_P1.pth")
    re_consistent_matrix_iter = valid(model, dataset_valid, expert_set, matrix_order)


if __name__ == '__main__':
    main()
    print("the end")

import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

Cardinal = 8
level = 3
Hide_layer_size = 28

class CVAE(nn.Module):
    """Implementation of CVAE(Conditional Variational Auto-Encoder)"""
    def __init__(self, feature_size: int, class_size: int, latent_size: int, card: int):
        super(CVAE, self).__init__()
        self.fc1 = nn.Linear(feature_size + class_size, 100)
        self.fc2_mu = nn.Linear(100, latent_size)
        self.fc2_log_std = nn.Linear(100, latent_size)
        self.fc3 = nn.Linear(latent_size + class_size, 100)
        self.fc4 = nn.Linear(100, feature_size)
        self.fc5 = nn.Linear(latent_size, 100)
        self.fc6_mu = nn.Linear(100, latent_size)
        self.vectorAttention = SelfAttentionPrediction(latent_size)
        self.log_var_kl = nn.Parameter(torch.zeros(1))
        self.log_var_attn = nn.Parameter(torch.zeros(1))
        self.log_var_rec = nn.Parameter(torch.zeros(1))
        self.card = card
        self.var_coef = nn.Parameter(torch.ones(feature_size)/feature_size)


    def encode(self, x, y):
        h1 = F.relu(self.fc1(torch.cat([x, y], dim=0)))  # concat features and labels
        mu = self.fc2_mu(h1)
        log_std_t = self.fc2_log_std(h1)
        log_std = torch.sigmoid(log_std_t)
        return mu, log_std


    def decode(self, z, y):
        h3 = F.relu(self.fc3(torch.cat([z, y], dim=0)))  # concat latents and labels
        recon = torch.sigmoid(self.fc4(h3))  # use sigmoid because the input image's pixel is between 0-1
        return recon


    def reparametrize(self, mu, log_std):
        #std = torch.exp(log_std)
        std = log_std
        z = mu + self.var_coef * std
        return z


    def forward(self, x, v, y):

        mu_e = []
        mu_d = []
        logstd = []
        attn_out_list = []
        z_d = torch.zeros_like(x)
        recon_x = torch.zeros_like(x)

        for i in range(level):
            if i < level - 1:
                mu_t, log_std_t = self.encode(x, y)
                mu_e.append(mu_t)
                logstd.append(log_std_t)
                z_e = self.reparametrize(mu_t, log_std_t)
                z_v = self.vectorAttention((z_e + v) * 0.5)
                attn_out_list.append(z_v)
                # discrete_zv = self.latent_discrete(z_v)
                x = z_v
            else:
                mu_t, log_std_t = self.encode(x, y)
                mu_e.append(mu_t)
                logstd.append(log_std_t)
                z_e = self.reparametrize(mu_t, log_std_t)
                # discrete_zv = self.latent_discrete(z_e)
                z_d = z_e

        for j in range(level):
            if j < level - 1:
                recon = self.decode(z_d, y)
                mu_d_t = self.fc6_mu(self.fc5(recon))
                mu_d.append(mu_d_t)
                # discrete_recon = self.latent_discrete(recon)
                recon_at = self.vectorAttention((recon + v) * 0.5)
                attn_out_list.append(recon_at)
                # discrete_at = self.latent_discrete(recon_at)
                z_d = recon_at
            else:
                recon = self.decode(z_d, y)
                mu_d_t = self.fc6_mu(self.fc5(recon))
                mu_d.append(mu_d_t)
                recon_x = recon
                break
        return recon_x, mu_e, mu_d, logstd, attn_out_list


    def loss_function(self, recon, x, mu_e, mu_d, log_std, attn_out_list, y) -> torch.Tensor:
        recon_loss = F.mse_loss(recon, x, reduction="sum")  # use "mean" may have a bad effect on gradients
        attn_loss = 0
        for attn_out in attn_out_list:
            attn_loss += F.mse_loss(attn_out, y, reduction="sum")
        kl_loss_u = 0

        std_loss = 0
        for i in range(level-1):
            temp_kl_loss = torch.pow((mu_e[i] - mu_d[level - 2 - i]), 2) # - log_std[i]
            kl_loss_u = kl_loss_u + temp_kl_loss
            std_loss += -log_std[i]
        #kl_loss = -0.5 * (1 + 2*log_std - mu.pow(2) - torch.exp(2*log_std))
        std_loss -= log_std[level-1]
        kl_loss = kl_loss_u + std_loss
        kl_loss = torch.sum(kl_loss)
        kl_loss_u = torch.sum(kl_loss_u)
        total_loss = (recon_loss * torch.exp(-self.log_var_rec) + self.log_var_rec / 3
                      + kl_loss * torch.exp(-self.log_var_kl) + self.log_var_kl / 3
                      + attn_loss * torch.exp(-self.log_var_attn) + self.log_var_attn / 3)

        return total_loss, kl_loss_u, attn_loss




    def calculat_nearest_one(self, x, vector):
        temp_x = x.detach().numpy()
        vector_len = len(vector)
        distance_iter = torch.zeros(vector_len)
        for i in range(vector_len):
            distance_iter[i] = torch.tensor(np.linalg.norm(temp_x - vector[i].numpy()))
        min_index = distance_iter.argmin()
        nearest_x = vector[min_index]
        return nearest_x


    def latent_discrete(self, z):
        discrete_vector = torch.tensor([0.003615785, 0.127711838, 0.251807892, 0.375903946, 0.5, 0.624096054,
                                        0.748192108, 0.872288162, 0.996384215])
        latent_len = len(z)
        discrete_z = torch.zeros(latent_len)
        for j in range(latent_len):
            discrete_z[j] = self.calculat_nearest_one(z[j], discrete_vector)
        return discrete_z



class SelfAttentionPrediction(nn.Module):
    def __init__(self, d_model):
        super(SelfAttentionPrediction, self).__init__()
        self.attention = Attention(d_model=d_model)
        self.ffn = nn.Linear(d_model, d_model)


    def forward(self, x):
        _x = x
        x = self.attention(q=x, k=x, v=x)
        x = (x + _x) * 0.5
        x = self.ffn(x)
        return x



class Attention(nn.Module):
    def __init__(self, d_model):
        super(Attention, self).__init__()
        self.attention = ScaleDotProductAttention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_concat = nn.Linear(d_model, d_model)

    def forward(self, q, k, v):

        q, k, v = torch.sigmoid(self.w_q(q)), torch.sigmoid(self.w_k(k)), torch.sigmoid(self.w_v(v))
        out, attention = self.attention(q, k, v)
        return out


class ScaleDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaleDotProductAttention, self).__init__()
        self.softmax = nn.Softmax(dim=-1)  # Softmax操作，用于最后的归一化处理

    def forward(self, q, k, v):

        d_tensor = len(k)
        q_array = q.detach().numpy()
        q_matrix = torch.tensor(np.repeat(q_array[:, None], d_tensor, axis=1))
        q_position_matrix = self.create_onehot_matrix_torch(d_tensor)
        k_array = k[:, None]
        score = ((q_matrix + q_position_matrix)@k_array) / math.sqrt(d_tensor)
        score = score.squeeze()
        score = self.softmax(score)
        v_tensor = score * v
        # print(f"The v_tensor is:", v_tensor)
        return v_tensor, score


    def create_onehot_matrix_torch(self, n):
        indices = torch.arange(n)
        one_hot_matrix = F.one_hot(indices, num_classes=n).float()
        return one_hot_matrix

# -*- coding:utf-8 -*-

import pickle
import sys

from utils import EarlyStopper,plot_metrics

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torch.nn.init as init
from torch.distributions import Normal
from torch.optim import SGD,Adam
from tqdm import tqdm
import traceback
from torch.optim.lr_scheduler import CosineAnnealingLR
import random


class DialogAttention_B1(nn.Module):
    '''
    in features: 768 for mpnet, 4096 for qwen3
    hidden_size:
    '''
    def __init__(self, device, in_features, hidden_size, dropout=0.2, with_position=False):
        super(DialogAttention_B1, self).__init__()
        self.device = device
        self.hidden_size = hidden_size
        self.with_position = with_position

        self.k_proj = nn.Linear(self.hidden_size, 1, bias=False)
        self.q_proj = nn.Linear(in_features, self.hidden_size)
        self.v_proj = nn.Linear(in_features, self.hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # if self.with_position:
        q = self.q_proj(x)  # 1 *  length * hidden_size
        v = self.v_proj(x)  # 1 *  length * hidden_size
        attention = self.k_proj(q).squeeze(-1)  # 1 * length * 1 -> 1 * length
        weight = F.softmax(attention, dim=-1).unsqueeze(-1)  # 1 * length * 1

        output = torch.sum(v * weight, dim=1)  # 1 * hidden_size
        return self.dropout(output), weight  # 1 * hidden_size


class CallAttention_B1(nn.Module):
    '''
    in features: 768 for mpnet, 4096 for qwen3
    hidden_size:
    '''
    def __init__(self, device, in_features, hidden_size, dropout=0.2):
        super(CallAttention_B1, self).__init__()

        self.device = device
        self.hidden_size = hidden_size

        self.k_proj = nn.Linear(self.hidden_size, 1, bias=False)
        self.q_proj = nn.Linear(in_features, self.hidden_size)
        self.v_proj = nn.Linear(in_features, self.hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x L * hidden_size

        q = self.q_proj(x)  # length * hidden_size
        v = self.v_proj(x)  # length * hidden_size
        attention = self.k_proj(q).squeeze(-1)  # length * 1 -> length
        weight = F.softmax(attention, dim=0).unsqueeze(-1)  # length * 1
        output = torch.sum(v * weight, dim=0).unsqueeze(0) # 1 * hidden_size

        return self.dropout(output), weight  # 1 * hidden_size


class HAN_B1(nn.Module):

    def __init__(self, device, configs, in_feature=768, hidden_size=256, e_feature=169, dropout=0.2, ):
        super(HAN_B1, self).__init__()

        self.device = device
        self.configs = configs
        self.in_feature = in_feature
        self.hidden_size = hidden_size


        if "relu" in self.configs["act"]:
            act1 = nn.LeakyReLU()
            act2 = nn.LeakyReLU()
        if "tanh" in self.configs["act"]:
            act1 = nn.Tanh()
            act2 = nn.Tanh()

        # self.rnn = nn.RNN(in_feature, hidden_size, rnn_layers, batch_first=True)
        self.dialog_attention = DialogAttention_B1(device, in_feature, hidden_size)
        self.call_attention = CallAttention_B1(device, hidden_size, hidden_size)

        self.yt_k_linear = nn.Linear(hidden_size, hidden_size)
        self.yt_v_linear = nn.Linear(hidden_size, hidden_size)
        self.yt_q_linear = nn.Linear(hidden_size, 1)
        self.cls_layer = nn.Sequential(
                            nn.Linear(hidden_size + self.configs['env_hidden_size'], 1),
                            nn.Sigmoid())



        self.env_layer = nn.Sequential(
            nn.Linear(e_feature, self.configs['env_hidden_size']),
            nn.LayerNorm(self.configs['env_hidden_size']),
            act1,
            nn.Dropout(p=dropout),
        )




        if self.configs["with_env"]:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size + self.configs["env_hidden_size"], 128),
                nn.LayerNorm(128),
                act2,
                nn.Dropout(p=dropout),
                nn.Linear(128, 2)
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size, 128),
                nn.LayerNorm(128),
                act2,
                nn.Dropout(p=dropout),
                nn.Linear(128, 2),
            )


    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')  # 推荐 ReLU 网络使用
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def position_embedding(self, max_length, d_model, base=1000):
        pe = torch.zeros(max_length, d_model, dtype=torch.float)  # size(max_sequence_length, d_model)
        exp_1 = torch.arange(d_model // 2, dtype=torch.float)  # 初始化一半维度，sin位置编码的维度被分为了两部分
        exp_value = exp_1 / (d_model / 2)

        alpha = 1 / (base ** exp_value)  # size(dmodel/2)
        out = torch.arange(max_length, dtype=torch.float)[:, None] @ alpha[None, :]  # size(max_sequence_length, d_model/2)
        embedding_sin = torch.sin(out)
        embedding_cos = torch.cos(out)

        pe[:, 0::2] = embedding_sin  # 奇数位置设置为sin
        pe[:, 1::2] = embedding_cos  # 偶数位置设置为cos
        return pe.unsqueeze(0).to(self.device)

    def reparameterize(self, mu, std):
        logvar = torch.log(torch.pow(std,2))
        return mu + std * torch.randn_like(std),mu,logvar

    def infer_yt(self, ss, env):
        '''
        :param ss: l * hidden_size
        :param env:
        :return:
        '''
        l = ss.shape[0]
        tmp = torch.tril(torch.ones(l, l)).bool()
        mask = torch.full((l, l), float('-inf'))
        mask = mask.masked_fill_(tmp, 0.0).to(self.device)

        v = self.yt_v_linear(ss)  # l * hidden
        k = self.yt_k_linear(ss)  # l * hidden
        k_q = self.yt_q_linear(k).squeeze(1) # l
        attention_score = F.softmax(mask + k_q, dim=-1)  # l * l

        attention_out = torch.matmul(attention_score, v)
        env_repeat = env.repeat(l, 1)

        cls_input = torch.concat([attention_out, env_repeat], dim=-1)
        yt = self.cls_layer(cls_input)    # l*1
        return yt

    def generate_yt(self, l, env):
        s_list = []
        s1 = torch.randn([self.hidden_size])
        s_list.append(s1)
        for i in range(1,l):
            s_list.append(Normal(s_list[-1], torch.ones_like(s_list[-1])).sample())

        ss = torch.stack(s_list, dim=0).to(self.device)
        env_repeat = env.repeat(l, 1)
        cls_input = torch.concat([ss, env_repeat], dim=-1)
        yt_prior = self.cls_layer(cls_input)
        return yt_prior


    def forward(self, q_a, env, reparameterize=False):

        hidden_state_list = []
        logvar_list = []
        mu_list = []
        dialog_weight_list = []

        call_num = len(q_a)  # l
        for i in range(call_num):
            hidden_state,dialog_weight = self.dialog_attention(q_a[i])  # 1 * hidden_size
            dialog_weight_list.append(dialog_weight)
            if reparameterize:
                std = torch.ones_like(hidden_state) * 0.01
                hidden_state, mu, logvar = self.reparameterize(hidden_state, std)
                mu_list.append(mu)
                logvar_list.append(logvar)
            hidden_state_list.append(hidden_state)

        # 计算call_attention

        dialog_x = torch.concat(hidden_state_list, dim=0)  # call_num * hidden_size

        call_attention_output,call_weight = self.call_attention(dialog_x)

        if self.configs["with_env"]:
            env_output = self.env_layer(env)
            cls_input = torch.concat([call_attention_output, env_output], dim=-1)
            output = self.classifier(cls_input)
        else:
            output = self.classifier(call_attention_output)

        # batch_size * 2
        yt = self.infer_yt(dialog_x, env_output)
        yt_prior = self.generate_yt(call_num, env_output)
        return output, mu_list, logvar_list, yt, yt_prior,dialog_weight_list,call_weight


# -*- coding: utf-8 -*-
"""
Created on Thu Sep 14 16:06:24 2023

@author: Sano
"""

import numpy as np
import torch
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from scipy.integrate import odeint
from torch_geometric.data import Data, DataLoader
from scipy.io import loadmat
import random


###***************************参数统一设置****************************


def get_parameter():

    # 节点数
    n = 360
    # 点和边的特征维数（指y的维数，x维数可能不同）
    dim = 10
    edge_dim = 1
    #L1正则化,聚合方式采用add，隐藏层100节点
    aggr = 'add'
    hidden = 300
    test = '_l1_'
    #点通过边传递的信息的维数:
    msg_dim = 30
    #设置连接边的约束方式
    edge_res = 'len'  #可选num, len，dist,
    #设置batch size
    batch = 16
    #设置epoch
    total_epochs = 100
    # 选择模型
    model = 'MP1'  #MP:massege passing 1指一种连接
    # 输入数据号
    num = '100206'
    # 选择节点特征
    nodef = 'none' # rcpt，myelin，myelin+rcpt
    # 设置连接的global参数
    G = 0.7 # global 参数，表示连接所占权重
    # 设置噪声（0-1）
    sigma = 0.01
    
    return n, dim, aggr, hidden, test, msg_dim, edge_res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma


###***********************function for train*******************************


def noramlization(data): #归一化函数
    minVals = data.min()
    maxVals = data.max()
    ranges = maxVals - minVals
    normData = np.zeros(np.shape(data))
    normData = data - np.tile(minVals, (data.shape[0], data.shape[1]))
    normData = normData/np.tile(ranges, (data.shape[0], data.shape[1]))
    return normData

def noised(data, sigma): # 加噪函数
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            for k in range(data.shape[2]):
                data[i,j,k] += random.gauss(0,sigma)
    return data

def add_nodef(data,myelin): # 输入data的第二维为输入维数，第三维为时间，第一维为脑区个数
    # myelin的第一维和data的第一维保持一致，第二维是特征维数
    myelin = np.expand_dims(myelin,2).repeat(data.shape[2],axis=2)
    output = np.concatenate((data,myelin),axis=1) # 按照第二维cat在一起
    return output

def read_data(num, res, edge_dim, model, nodef, G, sigma, batch): # 读取数据，生成train数据和testloader
    
    #set path
    inputpath = '/data9/lsx/NGSR/input/'
    truthpath = '/data9/lsx/NGSR/label/'
    dtipath = '/data9/lsx/NGSR/DTI_edge/'
    # distpath = '/data9/lsx/NGSR/Dist_edge/'
    # myelinpath = '/data9/lsx/NGSR/meylin_nodef/'
    # rcptpath = '/data9/lsx/NGSR/rcpt_total.mat'
    
    #读取dti数据
    dtidata = loadmat(dtipath + num + '_dti_edge.mat')   
    # #读取测地线距离数据
    # distdata = loadmat(distpath + num + '_geo_edge.mat')
    
    #分情况确定连接
    if res == 'len':
        edge_res = dtidata['Matrix_Length']
    elif res == 'num':
        edge_res = dtidata['Matrix_FNum']
    # elif res == 'dist':
    #     edge_res = distdata['data']
    #归一化
    edge_res = noramlization(edge_res) * G
    
    # edge的位置
    edge_index = torch.from_numpy(np.array(np.where(edge_res)))
    # edge的权重
    edge_attr = np.zeros((edge_index.shape[1], edge_dim))
    for i in range(0, edge_index.shape[1]):
        edge_attr[i,:] = edge_res[edge_index[0,i].item(),edge_index[1,i].item()]
    edge_attr = torch.from_numpy(np.array(edge_attr).astype(np.float32)) # edge都变成tensor格式
        
    
    # # 读取myelin数据
    # myelin = loadmat(myelinpath + num + '_Myelin.mat')
    # myelin = myelin['myelin'].astype(np.float32)
    # #归一化
    # myelin = (myelin - myelin.min()) / (myelin.max() - myelin.min())# 1*360
    # myelin = myelin.T # 变成360*1
    
    # # 读取神经递质受体数据
    # rcpt_total = loadmat(rcptpath)
    # rcpt_total = rcpt_total['data'].astype(np.float32)
    # rcpt_total = (rcpt_total - rcpt_total.min()) / (rcpt_total.max() - rcpt_total.min()) # 1*360
    # rcpt_total = rcpt_total.T # 变成360*1
    
    # 读取输入的fmri数据
    data = loadmat(inputpath + num + '_360_fmri.mat')
    data = data['data'].astype(np.float32)
    # 归一化
    data = (data - data.min()) / (data.max() - data.min())
    # # 标准化
    # m = np.mean(data)
    # sigma = np.std(data)
    # data = (data-m)/sigma
    # 加噪
    # data = noised(data,sigma) # 在训练中用了augment所以不需要额外加噪声，如果augment=false则可以在此处加噪
    
    # # 加上节点特征(如果nodef是其他值，则不加节点特征)
    # if nodef == 'myelin':
    #     data = add_nodef(data,myelin)
    # elif nodef == 'rcpt':
    #     data = add_nodef(data,rcpt_total)
    # elif nodef == 'myelin+rcpt':
    #     nf = np.concatenate((myelin,rcpt_total),axis=1)
    #     data = add_nodef(data,nf)
    data = torch.from_numpy(data)
    data=data.permute(2,0,1) # 转换成第一维时间，第二维节点数，第三维节点特征维数
    
    # 读取输出的fmri数据
    Y = loadmat(truthpath + num + '_360_fmri.mat')
    Y = Y['data'].astype(np.float32)
    Y = (Y - Y.min()) / (Y.max() - Y.min())
    Y = torch.from_numpy(Y)
    Y = Y.permute(2,0,1)
        
    ## 划分训练集和测试集
    Xtrain, Xtest, Ytrain, Ytest = train_test_split(data, Y, test_size=0.1, shuffle=False)
    # 加载测试集数据
    testloader = DataLoader(
        [Data(
            Xtest[i],
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=Ytest[i]) for i in range(len(Ytest))],
        batch_size=batch,
        shuffle=True
    )
    
    return Xtrain, Ytrain, edge_index, edge_attr, testloader

def new_loss(self, g, batch, n, test, augment=True, square=False):
    if square:
        return torch.sum((g.y - self.just_derivative(g, augment=augment))**2)
    else:
        base_loss = torch.sum(huber(g.y, self.just_derivative(g, augment=augment), 1))
        if test in ['_l1_', '_kl_']:
            s1 = g.x[self.edge_index[0]]
            s2 = g.x[self.edge_index[1]]
            ef = g.edge_attr[0:self.edge_index.shape[1], :]
            if test == '_l1_':
                m12 = self.message(s1, s2, ef)
                regularization = 1e-4
                #Want one loss value per row of g.y:
                normalized_l05 = torch.sum(torch.abs(m12))
                return base_loss, regularization * batch * normalized_l05 / n**2 * n
            elif test == '_kl_':
                regularization = 1
                #Want one loss value per row of g.y:
                tmp = torch.cat([s1. s2], dim=1)  # tmp has shape [E, 2 * in_channels]
                raw_msg = self.msg_fnc(tmp)
                mu = raw_msg[:, 0::2]
                logvar = raw_msg[:, 1::2]
                full_kl = torch.sum(torch.exp(logvar) + mu**2 - logvar)/2.0
                return base_loss, regularization * batch * full_kl / n**2 * n
        return base_loss
    
def huber(truth, pred, delta):
    loss = torch.where(torch.abs(truth - pred) < delta, 0.5*((truth-pred)**2), delta * torch.abs(truth-pred)-0.5*(delta**2))
    return loss
    
def value(self, g, augment=False):
    
    val_R2 = r2_score([item.cpu().detach().numpy() for item in g.y], [item.cpu().detach().numpy() for item in self.just_derivative(g, augment=augment)])
    val_cosine = torch.cosine_similarity(g.y, self.just_derivative(g, augment=augment))
    val_dist = torch.dist(g.y, self.just_derivative(g, augment=augment), p=2)
    return val_R2, val_cosine, val_dist




###*****************************function for test*****************************
 
def odefunc_first(y, edge_index, edge_attr, ogn):
    y = y.reshape(360, 11).astype(np.float32)
    cur = Data(
        x=torch.from_numpy(y).cuda(),
        edge_index=edge_index,
        edge_attr=edge_attr
    )

    dx = ogn.just_derivative(cur).cpu().detach().numpy()
    dx = dx.reshape(360,1)
    return dx.ravel()   
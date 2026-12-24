# -*- coding: utf-8 -*-
"""
Created on Thu Nov 23 10:29:49 2023

@author: Sano
"""

import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = '1' # 在import torch之前才能生效

# 把 model/ 加入模块搜索路径，复用其中的 models.py 与 utils.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model')))

import pickle as pkl
import numpy as np 
import utils
from models import OGN
from torch import from_numpy
from torch_geometric.data import Data, DataLoader
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from scipy.io import loadmat, savemat






def noramlization(data): #归一化函数
    minVals = data.min()
    maxVals = data.max()
    ranges = maxVals - minVals
    normData = np.zeros(np.shape(data))
    normData = data - np.tile(minVals, (data.shape[0], data.shape[1]))
    normData = normData/np.tile(ranges, (data.shape[0], data.shape[1]))
    return normData

def get_data(num, res, edge_dim, model, G, batch):
   inputpath = '/data9/lsx/NGSR/input/'
   truthpath = '/data9/lsx/NGSR/label/'
   dtipath = '/data9/lsx/NGSR/DTI_edge/'

   
   #读取dti数据
   dtidata = loadmat(dtipath + num + '_dti_edge.mat') 
   if res == 'len':
       edge_res = dtidata['Matrix_Length']
   elif res == 'num':
       edge_res = dtidata['Matrix_FNum']


   #归一化
   edge_res = noramlization(edge_res) * G
   
   # edge的位置
   edge_index = from_numpy(np.array(np.where(edge_res)))
   # edge的权重
   edge_attr = np.zeros((edge_index.shape[1], edge_dim))
   for i in range(0, edge_index.shape[1]):
       edge_attr[i,:] = edge_res[edge_index[0,i].item(),edge_index[1,i].item()]
   edge_attr = from_numpy(np.array(edge_attr).astype(np.float32)) # edge都变成tensor格式
       
   
   # 读取输入的fmri数据
   data = loadmat(inputpath + num + '_360_fmri.mat')
   data = data['data'].astype(np.float32)
   # 归一化
   data = (data - data.min()) / (data.max() - data.min()) 
   
   data = from_numpy(data)
   data=data.permute(2,0,1) # 转换成第一维时间，第二维节点数，第三维节点特征维数
   
   # 读取输出的fmri数据
   Y = loadmat(truthpath + num + '_360_fmri.mat')
   Y = Y['data'].astype(np.float32)
   Y = (Y - Y.min()) / (Y.max() - Y.min())
   Y = from_numpy(Y)
   Y = Y.permute(2,0,1)
   return data, Y, edge_index, edge_attr

def run(n, dim, aggr, hidden, test, msg_dim, batch, total_epochs, res, edge_dim, num, model, G, nodef):
    data, Y, edge_index, edge_attr = get_data(num, res, edge_dim, model, G, batch)

    ## 读取模型
    modelpath = '/data9/lsx/NGSR/results/models/' + num + '_' + res + '_' + model +'_'+ nodef +'_G='+ str(G)+'_models.pkl'
    recorded_models = pkl.load(open(modelpath, 'rb'))
    n_f = data.shape[2]
    ogn = OGN(n_f, msg_dim, dim, dt=0.7, hidden=hidden, edge_index=edge_index, edge_attr=edge_attr, aggr=aggr).cuda()
    ogn.cpu()
    ogn.load_state_dict(recorded_models) # 读取存储的模型
    ogn.cuda()
    
    times = 10
    start = int(data.shape[0]*0.9) # 采用测试集部分的数据
    ## 代数模型连续预测值
    y = np.asarray(data[start, :, :]) # 设置初始值 [360,10]
    datai = np.zeros((times*10+10, 360))
    datai[0:10,:] = y.T  # datai为[10，360]，需要转置
    for t in range(times):
        cur = Data(
            x=from_numpy(y).cuda(),
            edge_index=edge_index.cuda(),
            edge_attr=edge_attr.cuda()
        )

        y = ogn.just_derivative(cur).cpu().detach().numpy()
        # print('y.shape:', y.shape)
        i = 10*t
        datai[i+10:i+20,:] = y.T
    
    ## 代数模型分段预测值
    dataj = np.zeros((times*10+10, 360))
    dataj[0:10,:] = y.T  # datai为[10，360]，需要转置
    for t in range(times):
        y = np.asarray(data[start+10*t, :, :])
        cur = Data(
            x=from_numpy(y).cuda(),
            edge_index=edge_index.cuda(),
            edge_attr=edge_attr.cuda()
        )
        pred = ogn.just_derivative(cur).cpu().detach().numpy()
        j = 10*t
        dataj[j+10:j+20,:] = pred.T

    x_pred = np.array(dataj)
    x_continue_pred = np.array(datai)
    # print('x_pred shape:', x_pred.shape)

    ## 计算R2随时间的变化
    R2score = []
    MSEscore = []
    all_MAEscore = []
    for i in range(times-1):
        for j in range(10):
            R2 = r2_score(data[start+(i+1)*10, :, j], x_pred[(i+1)*10+j, :])
            R2score.append(R2)
    # print('R2:',R2score)

    ## 计算每个脑区的MAE随时间的变化
    for i in range(times-1):
        for j in range(10):
            all_MAE = list(map(abs, data[start+(i+1)*10, :, j]-x_pred[(i+1)*10+j,:]))  #360维list
            all_MAEscore.append(all_MAE)
            
    ## 计算每个脑区的MSE随时间的变化
    for i in range(times-1):
        for j in range(10):
            MSE = mean_squared_error(data[start+(i+1)*10, :, j],x_pred[(i+1)*10+j, :])
            MSEscore.append(MSE)
    # print('MSE:',MSEscore)
        
    ## 计算功能连接矩阵(分段预测)
    # x_pred = x_pred[:,:,0]
    net_pred = np.corrcoef(x_pred, y=None, rowvar=False)
    net_pred = np.array([net_pred])    
    # 计算真实序列
    x_truth = np.zeros((times*10+10, 360))
    x_truth[0:10,:] = data[start, :, :].T
    for i in range(times):
        x_truth[i*10+10:i*10+20,:] = data[start+(i+1)*10, :, :].T    
    net_truth = np.corrcoef(x_truth,y=None, rowvar=False) #功能连接矩阵
    net_truth = np.array([net_truth])
    recorded_net = np.concatenate((net_truth, net_pred), axis=0)

    

    ## 保存分段预测数据
    path = '/data9/lsx/NGSR/results/' + 'pred_data/' + 'G'+ str(int(10*G)) + '/'
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
    savemat(path + num + '_pred.mat',{'data':x_pred})

    
    ## 保存连续预测数据
    path = '/data9/lsx/NGSR/results/' + 'continue_pred_data/' + 'G'+ str(int(10*G)) + '/'
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
    savemat(path + num + '_continue_pred.mat',{'data':x_continue_pred})
    
    
    ## 保存功能连接矩阵
    path = '/data9/lsx/NGSR/results/' + 'pred_FC/' + 'G'+ str(int(10*G)) + '/'
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
    savemat(path + num + '_FC.mat',{'data':recorded_net})

    
    # ## 保存R2
    # path = '/data9/lsx/NGSR/results/' + 'pred_R2/' + 'G'+ str(int(10*G)) + '/'
    # folder = os.path.exists(path)
    # if not folder:
    #     os.makedirs(path)
    # pkl.dump(R2score, open(path + num + '_R2.pkl', 'wb'))
    
    # ## 保存MSE
    # path = '/data9/lsx/NGSR/results/' + 'pred_MSE/' + 'G'+ str(int(10*G)) + '/'
    # folder = os.path.exists(path)
    # if not folder:
    #     os.makedirs(path)
    # pkl.dump(MSEscore, open(path + num + '_MSE.pkl', 'wb'))
    
    ## 保存MAE
    path = '/data9/lsx/NGSR/results/' + 'rigion_MAE/' + 'G'+ str(int(10*G)) + '/'
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
    savemat(path + num + '_allMAE.mat',{'data':all_MAEscore})
    
    return

if __name__ == "__main__":
    # 设置模型参数
    n, dim, aggr, hidden, test, msg_dim, res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma = utils.get_parameter()

    for G in [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]:
        for num in ['100206','101309','102513','105216','105620','107321','108323',
                    '110411','111514','112314','112516','113215','114217','117324',
                    '118225','120111','121618','122620','124422','124826','129634',
                    '130619','134021','137027','138837','139839','141422','149337',
                    '150625','150928','153025','153631','156536','158035','160123',
                    '162228','164030','164636','167036','172130','172534','173435',
                    '173940','175338','175742','177645','177746','178142','178748',
                    '178849','179346','181232','182032','187345','187547','188448',
                    '188549','189349','191942','192035','192136','192641','194645',
                    '195445','198855','200109','201111','202719','204420',
                    '205725','208125','208327','209935','210011','211215','211417',
                    '239944','245333','250932','268850','270332','285345','285446',
                    '300618','309636','310621','316633','341834','361941','377451',
                    '386250','479762','480141','481951','497865','500222','524135',
                    '529953','547046','548250','553344','557857','567052','567961',
                    '568963','571144','573451','579867','581450','586460','599065',
                    '615744','616645','620434','626648','627852','657659','679568',
                    '679770','709551','715647','720337','729254','737960','749058',
                    '753150','767464','770352','782561','783462','789373','803240',
                    '820745','833148','837560','844961','849971','870861','872562',
                    '880157','899885','910443','917255','957974','965367','966975',
                    '987983','992673']:
            run(n, dim, aggr, hidden, test, msg_dim, batch, total_epochs, res, edge_dim, num, model, G, nodef)
            print('successful!')
    
    
    

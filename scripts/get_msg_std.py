# -*- coding: utf-8 -*-
"""
Created on Mon Nov 27 14:15:00 2023

@author: Sano
"""

import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = '1' # 在import torch之前才能生效

# 把 model/ 加入模块搜索路径，复用其中的 models.py 与 utils.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model')))

import pickle as pkl
import numpy as np 
import pandas as pd
import utils
from models import OGN
from torch import from_numpy, cat
from torch_geometric.data import Data, DataLoader
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error






def noramlization(data): #归一化函数
    minVals = data.min()
    maxVals = data.max()
    ranges = maxVals - minVals
    normData = np.zeros(np.shape(data))
    normData = data - np.tile(minVals, (data.shape[0], data.shape[1]))
    normData = normData/np.tile(ranges, (data.shape[0], data.shape[1]))
    return normData

def get_data(num, res, edge_dim, model, G, batch):
   inputpath = '/data9/lsx/NGSR/msg_input/'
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


def get_messages(ogn, test, dim, msg_dim, newtestloader): # 从节点到边

    def get_message_info(tmp, dim):
        ogn.cpu()

        s1 = tmp.x[tmp.edge_index[0]]  #边的顶点1
        # print("s1: ",s1.shape)
        s2 = tmp.x[tmp.edge_index[1]]   #边的顶点2
        # print("s2: ",s2.shape)
        attr = tmp.edge_attr   #边的权重
        # print('attr:',attr.shape)
        tmp = cat([s1, s2], dim=1)  # tmp has shape [E, 2 * in_channels]
        # print("tmp: ",tmp.shape)
        m12 = ogn.msg_fnc(tmp) * attr  #边传递的信息，维数为msg_dim
        # print('m12: ',m12.shape)

        all_messages = cat((
            s1,
            s2,
            attr,
            m12), dim=1) # 第一维是行，第二维是不同的columns
        
        columns = [elem%(k) for k in range(1, 11) for elem in 'x1%d'.split(' ')]
        columns += [elem%(k) for k in range(1, 11) for elem in 'x2%d'.split(' ')]
        columns += ['attr']
        columns += ['e%d'%(k,) for k in range(msg_dim)]


        return pd.DataFrame(
            data=all_messages.cpu().detach().numpy(),
            columns=columns
        )

    msg_info = []
    for i, g in enumerate(newtestloader):
        msg_info.append(get_message_info(g, dim))

    msg_info = pd.concat(msg_info)
    msg_info['dx'] = msg_info.x110 - msg_info.x210  #两个节点第一维特征的差值

    
    return msg_info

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
    
    ## load data
    dataloader = DataLoader(
        [Data(
            data[i],
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=Y[i]) for i in range(100,150)],# 只计算100个点，避免运算量过大
        batch_size=batch,
        shuffle=False
    )
    msg_info = get_messages(ogn, test, dim, msg_dim, dataloader)
    # msg_std = [np.std(msg_info['e%d'%(i,)]) for i in range(msg_dim)]
    

    # ## 保存标准差数据
    # path = '/data9/lsx/NGSR/results/' + 'msg_std/'
    # folder = os.path.exists(path)
    # if not folder:
    #     os.makedirs(path)
    # pkl.dump(msg_std, open(path + num + '_msgstd.pkl', 'wb'))
    
    ## 保存数据
    path = '/data9/lsx/NGSR/results/' + 'msg_forSR/'
    folder = os.path.exists(path)
    if not folder:
        os.makedirs(path)
    pkl.dump(msg_info, open(path + num + '_msg_info.pkl', 'wb'))
    return

if __name__ == "__main__":
    # 设置模型参数
    n, dim, aggr, hidden, test, msg_dim, res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma = utils.get_parameter()

    for num in ['100206','101309','102513','105216','105620','107321','108323',
                '110411','111514','112314','112516','113215','114217','117324',
                '118225','120111','121618','122620','124422','124826','129634',
                '130619','134021','137027','138837','139839','141422','149337',
                '150625','150928','153025','153631','156536','158035','160123',
                '162228','164030','164636','167036','172130','172534','173435',
                '173940','175338','175742','177645','177746','178142','178748',
                '178849','179346','181232','182032','187345','187547','188448',
                '188549','189349','191942','192035','192136','192641','194645',
                '195445','198855','200109','201111','202719','204420','205725',
                '208125','208327','209935','210011','211215','211417','239944',
                '245333','250932','268850','270332','285345','285446','300618',
                '309636','310621','316633','341834','361941','377451','386250',
                '479762','480141','481951','497865','500222','524135','529953',
                '547046','548250','553344','557857','567052','567961','568963',
                '571144','573451','579867','581450','586460','599065','615744',
                '616645','620434','626648','627852','657659','679568','679770',
                '709551','715647','720337','729254','737960','749058','753150',
                '767464','770352','782561','783462','789373','803240','820745',
                '833148','837560','844961','849971','870861','872562','880157',
                '899885','910443','917255','957974','965367','966975','987983',
                '992673']:
        run(n, dim, aggr, hidden, test, msg_dim, batch, total_epochs, res, edge_dim, num, model, G, nodef)
        print('successful!')

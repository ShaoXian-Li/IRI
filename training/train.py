# -*- coding: utf-8 -*-
"""
Created on Thu Sep 14 16:04:31 2023

@author: Sano
"""

import numpy as np
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = '1' # 在import torch之前才能生效

# 把 model/ 加入模块搜索路径，复用其中的 models.py 与 utils.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model')))

import torch
from torch.autograd import Variable
import utils
from sklearn.model_selection import train_test_split
from torch.optim import Adam
from torch_geometric.nn import MetaLayer, MessagePassing
import models
from models import OGN
from torch_geometric.data import Data, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau, OneCycleLR
from tqdm import tqdm
import pickle as pkl




def train(n, dim, aggr, hidden, test, msg_dim, res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma):
    
    # 读取数据
    Xtrain, Ytrain, edge_index, edge_attr, testloader = utils.read_data(num, res, edge_dim, model, nodef, G, sigma, batch)

    # 节点特征维数和连接边特征维数
    n_f = Xtrain.shape[2]
    print("nf=",n_f)
    n_ef = edge_attr.shape[1] #边的特征维数

    # 模型初始化
    ogn = OGN(n_f, msg_dim, dim, dt=0.7, hidden=hidden, edge_index=edge_index, edge_attr=edge_attr, aggr=aggr).cuda()

    #设置优化器与训练参数
    init_lr = 1e-4  #学习率
    opt = torch.optim.Adam(ogn.parameters(), lr=init_lr, weight_decay=1e-8) # 学习率与权重衰减，采用adam优化
    batch_per_epoch = int(Xtrain.shape[0] / batch)
    print("batch_per_epoch=",batch_per_epoch)
    sched = OneCycleLR(opt, max_lr=init_lr,
                        steps_per_epoch=batch_per_epoch,#len(trainloader),
                        epochs=total_epochs, 
                        final_div_factor=1e5) # step自动优化,学习率下降比例为

    # 训练数据记录
    loss_over_time = []
    R2_over_time = []
    valloss_over_time = []
    testloss_over_time = []
    ogn = ogn.cuda()
    recorded_models = []
    # 设置testloss初始化值
    cur_test_loss = 250.0

    #模型训练
    epoch = 0
    for epoch in tqdm(range(epoch, total_epochs)):
        ogn.cuda()
        total_loss = 0.0
        total_R2 = 0.0
        total_cosine = 0.0
        total_dist = 0.0
        i = 0
        num_items = 0
        # print("success initial")
        while i < batch_per_epoch:
            X_train, X_val, y_train, y_val = train_test_split(Xtrain, Ytrain, test_size=0.1, shuffle=True)
            batch_per_epoch = int(X_train.shape[0] / batch)
            trainloader = DataLoader(
                [Data(
                    Variable(X_train[i]),
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=Variable(y_train[i])) for i in range(len(y_train))],
                batch_size=batch,
                shuffle=True
            )
            valloader = DataLoader(
                [Data(
                    X_val[i],
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=y_val[i]) for i in range(len(y_val))],
                batch_size=batch,
                shuffle=True
            )
            for ginput in trainloader:
                # print("ginput:",ginput)
                if i >= batch_per_epoch:
                    break
                opt.zero_grad()
                ginput.x = ginput.x.cuda()
                ginput.y = ginput.y.cuda()
                ginput.edge_index = ginput.edge_index.cuda()
                ginput.edge_attr = ginput.edge_attr.cuda()
                ginput.batch = ginput.batch.cuda()
                if test in ['_l1_', '_kl_']:
                    loss, reg = utils.new_loss(ogn, ginput, batch, n, test, square=False)
                    ((loss + reg)/int(ginput.batch[-1]+1)).backward()
                else:
                    loss = ogn.loss(ginput, square=False)
                    (loss/int(ginput.batch[-1]+1)).backward()
                opt.step()
                sched.step()

                total_loss += loss.item()
                val_R2, val_cosine, val_dist = utils.value(ogn, ginput)
                total_R2 += val_R2.item()
                # total_cosine += val_cosine.item()
                # total_dist += val_dist.item()
                i += 1
                num_items += int(ginput.batch[-1]+1)
                del loss, reg, val_R2, val_cosine, val_dist

        cur_loss = total_loss/num_items
        cur_R2 = total_R2/num_items
        print('loss:',cur_loss)
        print('R2:',cur_R2)
        # print('cosine:',cur_cosine)
        # print('dist:',cur_dist)
        loss_over_time.append(cur_loss)
        R2_over_time.append(cur_R2)
        del total_loss, total_R2, cur_loss, cur_R2


        #验证
        total_val_loss = 0.0
        for gval in valloader:
            gval.x = gval.x.cuda()
            gval.y = gval.y.cuda()
            gval.edge_index = gval.edge_index.cuda()
            gval.edge_attr = gval.edge_attr.cuda()
            gval.batch = gval.batch.cuda()
            val_loss,val_reg = utils.new_loss(ogn, gval, batch, n, test, square=False)
            total_val_loss += val_loss.item()
            del val_loss,val_reg
            
        cur_val_loss = total_val_loss/num_items
        del total_val_loss
        print('valloss:',cur_val_loss)
        
        # 测试
        if epoch > 0:
            total_test_loss = 0.0
            if cur_val_loss < min(valloss_over_time):
                for gtest in testloader:
                    gtest.x = gtest.x.cuda()
                    gtest.y = gtest.y.cuda()
                    gtest.edge_index = gtest.edge_index.cuda()
                    gtest.edge_attr = gtest.edge_attr.cuda()
                    gtest.batch = gtest.batch.cuda()
                    test_loss,test_reg = utils.new_loss(ogn, gtest, batch, n, test, square=False)
                    total_test_loss += test_loss.item()
                    del test_loss,test_reg
                cur_test_loss = total_test_loss/num_items
                testloss_over_time.append(cur_test_loss)
                print('testloss_decline:',cur_test_loss)
            else:
                testloss_over_time.append(cur_test_loss)
                print('testloss_unchange:',cur_test_loss)
        else:
            total_test_loss = 0.0
            for gtest in testloader:
                gtest.x = gtest.x.cuda()
                gtest.y = gtest.y.cuda()
                gtest.edge_index = gtest.edge_index.cuda()
                gtest.edge_attr = gtest.edge_attr.cuda()
                gtest.batch = gtest.batch.cuda()
                test_loss,test_reg = utils.new_loss(ogn, gtest, batch, n, test, square=False)
                total_test_loss += test_loss.item()
                del test_loss,test_reg
            cur_test_loss = total_test_loss/num_items
            testloss_over_time.append(cur_test_loss)
            print('testloss_decline:',cur_test_loss)
                
        valloss_over_time.append(cur_val_loss)
        print('min_valloss:',min(valloss_over_time))

                
        # 保存最优模型
        if cur_val_loss <= min(valloss_over_time):
            ogn.cpu()
            recorded_models = ogn.state_dict()
            print('models_update')
        del cur_val_loss, total_test_loss
            
    pkl.dump(loss_over_time,
        open('/data9/lsx/NGSR/results/loss/'+ num + '_' + res + '_' + model +'_'+nodef+'_G='+ str(G)+'_models_loss.pkl', 'wb'))
    pkl.dump(R2_over_time,
        open('/data9/lsx/NGSR/results/loss/'+ num + '_' + res + '_' + model +'_'+nodef+'_G='+ str(G)+'_models_R2.pkl', 'wb'))
    pkl.dump(valloss_over_time,
        open('/data9/lsx/NGSR/results/loss/'+ num + '_' + res + '_' + model +'_'+nodef+'_G='+ str(G)+'_models_valloss.pkl', 'wb'))
    pkl.dump(testloss_over_time,
        open('/data9/lsx/NGSR/results/loss/'+ num + '_' + res + '_' + model +'_'+nodef+'_G='+ str(G)+'_models_testloss.pkl', 'wb'))
    pkl.dump(recorded_models,
        open('/data9/lsx/NGSR/results/models/' + num + '_' + res + '_' + model +'_'+nodef+'_G='+ str(G)+'_models.pkl', 'wb'))
    
    return


def run():
    n, dim, aggr, hidden, test, msg_dim, res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma = utils.get_parameter()
    # train(n, dim, aggr, hidden, test, msg_dim, res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma)

    for G in [0.7,0.8,0.9,1]:
        # for num in ['101309','102513','105216','105620','107321','108323']:
        # for num in ['110411','111514','112314','112516','113215','114217']:
        # for num in ['117324','118225','120111','121618','122620','124422']:
        # for num in ['124826','129634','130619','134021','137027','138837']:
        # for num in ['139839','141422','149337','150625','150928','153025']:
        # for num in ['153631','156536','158035','160123','162228','164030']:
        # for num in ['164636','167036','172130','172534','173435','173940']:
        # for num in ['175338','175742','177645','177746','178142','178748']:
        # for num in ['178849','179346','181232','182032','187345','187547']:
        # for num in ['188448','188549','189349','191942','192035','192136']:
        # for num in ['202719','204420','205725','208125','208327','209935']:
        # for num in ['210011','211215','211417','239944','245333','250932']:
        # for num in ['268850','270332','285345','285446','300618','309636']:  
        # for num in ['310621','316633','341834','361941','377451','386250']:
        # for num in ['479762','480141','481951','497865','500222','524135']:
        # for num in ['529953','547046','548250','553344','557857','567052']:
        # for num in ['567961','568963','571144','573451','579867','581450']:
        # for num in ['586460','599065','615744','616645','620434','626648']:
        # for num in ['627852','657659','679568','679770','709551','715647']:
        # for num in ['720337','729254','737960','749058','753150','767464']:
        # for num in ['770352','782561','783462','789373','803240','820745']:
        # for num in ['833148','837560','844961','849971','870861','872562']:
        # for num in ['880157','899885','910443','917255','957974','965367']:
        # for num in ['966975','987983','992673']:
        for num in ['100206']:
            
            tmp = train(n, dim, aggr, hidden, test, msg_dim, res, batch, total_epochs, edge_dim, num, model, nodef, G, sigma)
    return 
## 执行函数
if __name__ == "__main__":
    # 设置模型参数
    torch.ones(1).cuda()
    run()

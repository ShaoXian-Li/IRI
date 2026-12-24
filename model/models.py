# -*- coding: utf-8 -*-
"""
Created on Mon Sep 18 16:57:45 2023

@author: Sano
"""

import numpy as np
import torch
from torch import nn
from torch.functional import F
from torch.optim import Adam
from torch_geometric.nn import MetaLayer, MessagePassing
from torch.nn import Sequential as Seq, Linear as Lin, ReLU, Softplus
from torch.autograd import Variable, grad

class GN(MessagePassing):        ## 连接边的权重直接scale
    def __init__(self, n_f, msg_dim, ndim, hidden=300, aggr='add'):
        super(GN, self).__init__(aggr=aggr)  # "Add" aggregation.
        self.msg_fnc = Seq(
            Lin(2*n_f, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            ##(Can turn on or off this layer:)
            Lin(hidden, hidden), 
            ReLU(),
            Lin(hidden, msg_dim)
        )
        
        self.node_fnc = Seq(
            Lin(msg_dim+n_f, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, hidden),
            ReLU(),
            Lin(hidden, ndim)
        )
    
    #[docs]
    def forward(self, x, edge_index, edge_attr):
        #x is [n, n_f]
        x = x
        return self.propagate(edge_index, size=(x.size(0), x.size(0)), x=x, edge_attr=edge_attr)
      
    def message(self, x_i, x_j, edge_attr):
        # x_i has shape [n_e, n_f]; x_j has shape [n_e, n_f]
        tmp = torch.cat([x_i, x_j], dim=1)  # tmp has shape [E, 2 * in_channels]
        return self.msg_fnc(tmp) * edge_attr
       
    def update(self, aggr_out, x=None):
        # aggr_out has shape [n, msg_dim]
        # tmp = torch.cat([x[:,10].unsqueeze(1), aggr_out], dim=1)
        tmp = torch.cat([x, aggr_out], dim=1)
        return self.node_fnc(tmp) #[n, nupdate]
    
class OGN(GN):
    def __init__(
		self, n_f, msg_dim, ndim, dt,
		edge_index, edge_attr, aggr='add', hidden=300, nt=1):

        super(OGN, self).__init__(n_f, msg_dim, ndim, hidden=hidden, aggr=aggr)
        self.dt = dt
        self.nt = nt
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.ndim = ndim
    
    def just_derivative(self, g, augment=False, augmentation=0.01):
        #x is [n, n_f]f
        x = g.x
        ndim = self.ndim
        if augment:
            augmentation = torch.randn(1, ndim)*augmentation
            augmentation = augmentation.repeat(len(x), 1).to(x.device)
            # print('x type:',x.dtype)
            # print('augmentation type', augmentation.dtype)
            x = x.index_add(1, torch.arange(ndim).to(x.device), augmentation) 
        
        edge_index = g.edge_index
        edge_attr = g.edge_attr
        
        
        return self.propagate(
                edge_index, size=(x.size(0), x.size(0)),
                x=x, edge_attr=edge_attr)
    
    def loss(self, g, augment=True, square=False, augmentation=3, **kwargs):
        if square:
            return torch.sum((g.y - self.just_derivative(g, augment=augment, augmentation=augmentation))**2)
        else:
            return torch.sum(torch.abs(g.y - self.just_derivative(g, augment=augment)))
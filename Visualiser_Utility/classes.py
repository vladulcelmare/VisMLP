import torch
import torch.nn as nn
from torch.nn import functional as F
import matplotlib


## data segment

class MLP_Layers(nn.Module):
    '''Layers class if user chooses MLP,
       useful for making simpler code,
       whole purpose is to store all of the hidden layers so we can data thru the neural net, 
       same parameters as MLP class, only adding :
       type = what activation function does the user want, selects between tanh, GELU, RELU'''
    
    def __init__(self, embedding_number, IO_number, type):
        if type == 'tanh':
            self.seq = nn.Sequential(nn.Linear(embedding_number, 4*embedding_number),
                                     nn.BatchNorm1d(4*embedding_number),
                                     nn.Tanh(),
                                     nn.Linear(4*embedding_number, embedding_number),
                                     )
        if type == 'GELU':
            self.seq = nn.Sequential(nn.Linear(embedding_number, 4*embedding_number),
                                     nn.BatchNorm1d(4*embedding_number),
                                     nn.GELU(),
                                     nn.Linear(4*embedding_number, embedding_number),
                                     )
        if type == 'RELU':
            self.seq = nn.Sequential(nn.Linear(embedding_number, 4*embedding_number),
                                     nn.BatchNorm1d(4*embedding_number),
                                     nn.ReLU(),
                                     nn.Linear(4*embedding_number, embedding_number),
                                     )
    def forward(self, x):
        return self.seq(x)

class MLP(nn.Module):
    '''Basic MultiLayer Perceptron, 
       embedding_number = how many unique 'trainable' traits for each unique symbol, 
       IO_number = number of unique symbols that are fed into and require probs'''
      
    def __init__(self, embedding_number, IO_number):
        super().__init__()
        self.embeddings = nn.Embedding(IO_number, embedding_number)
        self.apply(self.init_layers)

    def init_layers(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                  torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
    def forward(self, x):

        

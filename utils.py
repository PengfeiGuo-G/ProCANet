import sys
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder
import numpy as np
from sklearn.linear_model import LogisticRegression
from data.randaugment import RandAugmentMC

import scipy.stats
import time
import shutil

import torch
import torch.nn.functional as F



def mean_confidence_interval(data, confidence=0.95):
    a = 1.0 * np.array(data)
    n = len(a)
    m, se = np.mean(a), scipy.stats.sem(a)
    h = se * scipy.stats.t._ppf((1 + confidence) / 2., n - 1)
    return m, h

def compute_acc(logits, label, reduction='mean'):
    ret = (torch.argmax(logits, dim=1) == label).float()
    if reduction == 'none':
        return ret.detach()
    elif reduction == 'mean':
        return ret.mean().item()

def compute_logits(feat, proto, metric='cos', temp=1.0):
    assert feat.dim() == proto.dim()

    if feat.dim() == 2:
        if metric == 'dot':
            logits = torch.mm(feat, proto.t())  # torch.t()，对小于等于二维的张量求转置  torch.mm 矩阵乘法
        elif metric == 'cos':
            logits = torch.mm(F.normalize(feat, dim=-1),
                              F.normalize(proto, dim=-1).t())
        elif metric == 'sqr':
            logits = -(feat.unsqueeze(1) -
                       proto.unsqueeze(0)).pow(2).sum(dim=-1)

    elif feat.dim() == 3:
        if metric == 'dot':
            logits = torch.bmm(feat, proto.permute(0, 2, 1))  # [4,75,512] * [4, 512, 5] = [4, 75, 5]
        elif metric == 'cos':
            logits = torch.bmm(F.normalize(feat, dim=-1),
                               F.normalize(proto, dim=-1).permute(0, 2, 1))
        elif metric == 'sqr':
            logits = -(feat.unsqueeze(2) -
                       proto.unsqueeze(1)).pow(2).sum(dim=-1)

    return logits * temp


EPS = 1e-8

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU
    torch.cuda.manual_seed(seed)  # GPU
    torch.cuda.manual_seed_all(seed)  # All GPU
    os.environ['PYTHONHASHSEED'] = str(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def LR(support, support_y, query):
    support = support.detach().cpu().numpy()
    support_y = support_y.detach().cpu().numpy()
    query = query.detach().cpu().numpy()
    clf = LogisticRegression(penalty='l2',
                             random_state=0,
                             C=1.0,
                             solver='lbfgs',
                             max_iter=1000,
                             multi_class='multinomial')
    clf.fit(support, support_y)
    predict = clf.predict(query)
    return torch.tensor(predict)


def normalize(x, epsilon=EPS):
    # x[n, d]
    x = x / (x.norm(p=2, dim=1, keepdim=True) + epsilon)
    return x

class Averager():

    def __init__(self):
        self.n = 0
        self.v = 0

    def add(self, x):
        self.v = (self.v * self.n + x) / (self.n + 1)
        self.n += 1

    def item(self):
        return self.v

def time2str(x):
    x = int(x)
    if x >= 3600:
        m = x//60
        h = m//60
        m = m % 60
        return '{}h{}m'.format(h,m)
    if x >= 60:
        m = x//60
        s = m % 60
        return '{}m{}s'.format(m,s)
    return '{}s'.format(x)

class Timer:
    def __init__(self):
        self.o = time.time()

    def s(self):
        self.o = time.time()

    def measure(self, p=1):
        x = (time.time() - self.o) / p
        return x

def ensure_path(path, remove=True):
    # 提取路径最后的文件夹名称
    basename = os.path.basename(path.rstrip('/'))

    # 如果给定的路径已经存在，则确定是否删除旧路径；否则直接创建一个新的空文件夹
    # 优先级 and > or
    # 如果 remove标志为真且basename以 _开始   或者   用户输入不为 n， 则删除已有的文件，并且重新创新一个同名的空文件夹
    if os.path.exists(path):
        if sys.gettrace() is None:
            if remove and (basename.startswith('_')
                           or input('{} exists, remove? ([y]/n): '.format(path)) != 'n'):
                shutil.rmtree(path)  # shutil.rmtree(path)递归的删除指定路径中的所有文件
                os.makedirs(path)  #
    else:
        os.makedirs(path)

def set_log_path(path):
    """
    函数的作用是将path设置成一个全局的变量，供其他文件使用（特别是日志文件）
    Args:
        path:
    Returns:
    """
    global _log_path
    _log_path = path

def log(obj, filename='log.txt',printlog=True):
    if printlog:
        print(obj)
    if _log_path is not None:
        with open(os.path.join(_log_path, filename), 'a') as f:
            print(obj, file=f)

def fix_random_seeds(seed=0):
    """
    Fix random seeds.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False  # This can slow down training
    torch.backends.cudnn.deterministic = True

def compute_n_params(model, return_str=True):
    tot = sum(p.numel() for p in model.parameters())
    if return_str:
        if tot >= 2**20:
            return '{:.1f}MiB'.format(tot / 2**20)
        else:
            return '{:.1f}KiB'.format(tot / 2**10)
    else:
        return tot

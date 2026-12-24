import math

import torch
from torch import nn


class SingleCNN(nn.Module):
    """Table 1: the same single-image encoder is used across domains/channels."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                               nn.Conv2d(128,128,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                               nn.Flatten(),nn.Linear(128*32*32,128),nn.ReLU())

    def forward(self,x):
        b,c,h,w=x.shape
        return self.net(x.reshape(b*c,1,h,w)).reshape(b,c,128).mean(dim=1)


class Fusion(nn.Module):
    def __init__(self,heads=4,dropout=.3,positional_encoding_base=10000):
        super().__init__()
        pe=torch.zeros(3,128)
        rates=torch.exp(torch.arange(0,128,2)*(-math.log(positional_encoding_base)/128))
        pos=torch.arange(3).float().unsqueeze(1)
        pe[:,0::2]=torch.sin(pos*rates);pe[:,1::2]=torch.cos(pos*rates)
        self.register_buffer('pe',pe)
        self.q,self.k,self.v=nn.Linear(128,128),nn.Linear(128,128),nn.Linear(128,128)
        self.attention=nn.MultiheadAttention(128,heads,dropout=dropout,batch_first=True)
        self.norm1,self.norm2=nn.LayerNorm(128),nn.LayerNorm(128)
        self.drop=nn.Dropout(dropout)
        self.ffn=nn.Sequential(nn.Linear(128,512),nn.ReLU(),nn.Dropout(dropout),nn.Linear(512,128))

    def forward(self,tokens,domains):
        x=torch.stack(tokens,dim=1)+self.pe[list(domains)].unsqueeze(0)
        # For a two-domain ablation without TF, the last available token is the query.
        q,k,v=self.q(x[:,-1:]),self.k(x[:,:-1]),self.v(x[:,:-1])
        updated=torch.softmax(q@k.transpose(-1,-2)/math.sqrt(128),dim=-1)@v
        x=torch.cat([x[:,:-1],updated],dim=1)
        attended,_=self.attention(x,x,x,need_weights=False)
        x=self.norm1(x+self.drop(attended))
        return self.norm2(x+self.drop(self.ffn(x))).mean(dim=1)


class MLPHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(128,256)
        self.hidden=nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),
                                  nn.Linear(128,128),nn.ReLU(),nn.Linear(128,5))

    def forward(self,x,width):
        x=torch.relu(self.input(x))
        mask=(torch.arange(256,device=x.device)<width).to(x.dtype)
        return self.hidden(x*mask)


class TAMLP(nn.Module):
    def __init__(self,name,heads=4,dropout=.3,positional_encoding_base=10000):
        super().__init__()
        self.name=name
        self.domains={'time-freq':(0,1),'time-tf':(0,2),'freq-tf':(1,2)}.get(name,(0,1,2))
        self.use_fusion=name not in ('A-MLP','MLP')
        if self.use_fusion:
            self.encoder=SingleCNN();self.fusion=Fusion(heads,dropout,positional_encoding_base)
        self.head=MLPHead()
        self.width=128

    def features(self,raw,time,freq,tf):
        if not self.use_fusion:
            # Direct fixed-length representation for the classifier-only ablation.
            return torch.nn.functional.adaptive_avg_pool1d(raw,32).flatten(1)
        images=(time,freq,tf)
        return self.fusion([self.encoder(images[d]) for d in self.domains],self.domains)

    def forward(self,raw,time,freq,tf):
        return self.head(self.features(raw,time,freq,tf),self.width)


class CNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(4,64,7,padding=3),nn.ReLU(),nn.MaxPool1d(4),
                                nn.Conv1d(64,128,5,padding=2),nn.ReLU(),nn.MaxPool1d(4))
        self.lstm=nn.LSTM(128,64,batch_first=True,bidirectional=True)
        self.out=nn.Linear(128,5)

    def forward(self,raw,time,freq,tf):
        x,_=self.lstm(self.conv(raw).transpose(1,2))
        return self.out(x.mean(dim=1))


class MultiScale(nn.Module):
    """Local multi-scale feature-interaction baseline reimplementation."""
    def __init__(self,dropout=.3):
        super().__init__()
        self.branches=nn.ModuleList([nn.Sequential(nn.Conv1d(4,32,k,padding=k//2),nn.ReLU(),
                                      nn.MaxPool1d(4),nn.Conv1d(32,64,3,padding=1),nn.ReLU(),
                                      nn.AdaptiveAvgPool1d(16)) for k in (3,7,15)])
        self.mix=nn.Sequential(nn.Conv1d(192,128,1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),
                               nn.Dropout(dropout),nn.Linear(128,5))

    def forward(self,raw,time,freq,tf):return self.mix(torch.cat([net(raw) for net in self.branches],dim=1))


class ResidualBlock(nn.Module):
    def __init__(self,ci,co,stride):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(ci,co,3,stride,padding=1,bias=False),nn.BatchNorm2d(co),nn.ReLU(),
                                nn.Conv2d(co,co,3,padding=1,bias=False),nn.BatchNorm2d(co))
        self.skip=nn.Identity() if stride==1 and ci==co else nn.Sequential(nn.Conv2d(ci,co,1,stride,bias=False),nn.BatchNorm2d(co))

    def forward(self,x):return torch.relu(self.body(x)+self.skip(x))


class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[nn.Conv2d(4,64,7,2,3,bias=False),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(3,2,1)]
        ci=64
        for co in (64,128,256,512):
            layers += [ResidualBlock(ci,co,1 if ci==co else 2),ResidualBlock(co,co,1)]
            ci=co
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,5))

    def forward(self,raw,time,freq,tf):return self.net(time)


class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(4,64,11,4,2),nn.ReLU(),nn.MaxPool2d(3,2),
                               nn.Conv2d(64,192,5,padding=2),nn.ReLU(),nn.MaxPool2d(3,2),
                               nn.Conv2d(192,384,3,padding=1),nn.ReLU(),nn.Conv2d(384,256,3,padding=1),nn.ReLU(),
                               nn.Conv2d(256,256,3,padding=1),nn.ReLU(),nn.MaxPool2d(3,2),
                               nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Dropout(.5),nn.Linear(2304,1024),nn.ReLU(),
                               nn.Dropout(.5),nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,5))

    def forward(self,raw,time,freq,tf):return self.net(time)


class ResidualRecurrent(nn.Module):
    """Local residual/recurrent classifier scaffold for the DRHRML comparison."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(4,64,7,padding=3),nn.ReLU(),nn.MaxPool1d(4))
        self.residual=nn.Sequential(nn.Conv1d(64,64,3,padding=1),nn.ReLU(),nn.Conv1d(64,64,3,padding=1))
        self.rnn=nn.GRU(64,64,batch_first=True,bidirectional=True)
        self.out=nn.Linear(128,5)

    def forward(self,raw,time,freq,tf):
        x=self.stem(raw);x=torch.relu(x+self.residual(x));x,_=self.rnn(x.transpose(1,2))
        return self.out(x.mean(dim=1))


def build(name,cfg):
    # Replace entries with the author's exact baseline implementations when available.
    if name=='CNN-BiLSTM':return CNNBiLSTM()
    if name=='MSIFNM':return MultiScale(cfg['dropout'])
    if name=='ResNet':return ResNet()
    if name=='AlexNet':return AlexNet()
    if name=='DRHRML':return ResidualRecurrent()
    return TAMLP(name,cfg['attention_heads'],cfg['dropout'],cfg['positional_encoding_base'])


def search_type(name):
    if name=='T-A-MLP-random':return 'random'
    if name in ('T-A-MLP','A-MLP','time-freq','time-tf','freq-tf'):return 'alpha'
    return None

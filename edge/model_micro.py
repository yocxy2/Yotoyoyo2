"""wifi-densepose-mmfi-pose — EDGE variant 'micro' (75,237 params, 74.65% torso-PCK@20).
Beats MultiFormer (72.25%) at 31x fewer params than the flagship; ~37 KB int4 / 73 KB int8.

    import torch
    from model_micro import Micro
    net = Micro(na=3); net.load_state_dict(torch.load("pose_micro.pt", map_location="cpu")); net.eval()
    kp = net(torch.randn(1,3,114,10)).reshape(1,17,2)   # MM-Fi CSI amplitude, per-sample standardized
"""
import numpy as np, torch, torch.nn as nn

EDGES=[(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
_A=np.eye(17,dtype=np.float32)
for _i,_j in EDGES: _A[_i,_j]=_A[_j,_i]=1.0
_A=_A/_A.sum(1,keepdims=True)


class GR(nn.Module):
    def __init__(s,d,h=64):
        super().__init__();s.inp=nn.Linear(d+2,h);s.g1=nn.Linear(h,h);s.g2=nn.Linear(h,h);s.out=nn.Linear(h,2)
        s.register_buffer("A",torch.tensor(_A))
    def forward(s,z,kp0):
        B=z.shape[0];f=torch.relu(s.inp(torch.cat([z.unsqueeze(1).expand(-1,17,-1),kp0],-1)))
        f=torch.relu(s.g1(torch.einsum('ij,bjh->bih',s.A,f)));f=torch.relu(s.g2(torch.einsum('ij,bjh->bih',s.A,f)));return kp0+0.3*torch.tanh(s.out(f))


class Micro(nn.Module):
    """64-dim, 1-layer / 2-head transformer + attention pool + skeleton-graph head. 75,237 params."""
    def __init__(s,na=3,nsc=114,nt=10,d=64,L=1,H=2):
        super().__init__();s.proj=nn.Linear(na*nsc,d);s.pos=nn.Parameter(torch.randn(1,nt,d)*0.02)
        e=nn.TransformerEncoderLayer(d,H,d*2,dropout=0.1,batch_first=True,activation='gelu');s.tf=nn.TransformerEncoder(e,L);s.att=nn.Linear(d,1)
        s.head=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(0.2),nn.Linear(d,34));s.gr=GR(d);s.na,s.nsc,s.nt=na,nsc,nt
    def forward(s,x):                                    # x: [B,3,114,10] CSI amplitude (per-sample standardized)
        B=x.shape[0];t=x.permute(0,3,1,2).reshape(B,s.nt,s.na*s.nsc);h=s.proj(t)+s.pos;h=s.tf(h)
        w=torch.softmax(s.att(h),1);z=(h*w).sum(1);kp0=torch.sigmoid(s.head(z)).reshape(B,17,2)
        return s.gr(z,kp0).reshape(B,34)                 # -> [B,34] = 17 (x,y) in [0,1]

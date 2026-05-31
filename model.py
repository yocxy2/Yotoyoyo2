"""wifi-densepose-mmfi-pose model definition. Load pose_mmfi_best.pt into TF(na=3)."""
import numpy as np, torch, torch.nn as nn

# COCO 17-joint skeleton (for the graph refinement head)
EDGES = [(0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
_A = np.eye(17, dtype=np.float32)
for _i, _j in EDGES: _A[_i,_j] = _A[_j,_i] = 1.0
_A = _A / _A.sum(1, keepdims=True)


class GR(nn.Module):
    """Skeleton-graph refinement: nudges joints toward anatomically consistent positions."""
    def __init__(s, d=256, h=96):
        super().__init__()
        s.je = nn.Parameter(torch.randn(17, 32) * 0.02)
        s.inp = nn.Linear(d + 34, h); s.g1 = nn.Linear(h, h); s.g2 = nn.Linear(h, h); s.out = nn.Linear(h, 2)
        s.register_buffer("A", torch.tensor(_A))
    def forward(s, z, kp0):
        B = z.shape[0]
        f = torch.relu(s.inp(torch.cat([z.unsqueeze(1).expand(-1,17,-1), s.je.unsqueeze(0).expand(B,-1,-1), kp0], -1)))
        f = torch.relu(s.g1(torch.einsum('ij,bjh->bih', s.A, f)))
        f = torch.relu(s.g2(torch.einsum('ij,bjh->bih', s.A, f)))
        return kp0 + 0.3 * torch.tanh(s.out(f))


class TF(nn.Module):
    """Transformer encoder + temporal attention pooling + skeleton-graph head."""
    def __init__(s, na=3, nsc=114, nt=10, d=256, L=4, H=8):
        super().__init__()
        s.proj = nn.Linear(na*nsc, d); s.pos = nn.Parameter(torch.randn(1, nt, d) * 0.02)
        e = nn.TransformerEncoderLayer(d, H, d*2, dropout=0.2, batch_first=True, activation='gelu')
        s.tf = nn.TransformerEncoder(e, L); s.att = nn.Linear(d, 1)
        s.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 34))
        s.gr = GR(d); s.na, s.nsc, s.nt = na, nsc, nt
    def forward(s, x):                                   # x: [B, 3, 114, 10] CSI amplitude (per-sample standardized)
        B = x.shape[0]
        t = x.permute(0,3,1,2).reshape(B, s.nt, s.na*s.nsc)
        h = s.proj(t) + s.pos; h = s.tf(h)
        w = torch.softmax(s.att(h), 1); z = (h*w).sum(1)
        kp0 = torch.sigmoid(s.head(z)).reshape(B, 17, 2)
        return s.gr(z, kp0).reshape(B, 34)               # -> [B, 34] = 17 keypoints (x,y) in [0,1]

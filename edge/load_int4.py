"""Load the int4-QAT 'micro' edge model. Verified deployed accuracy: 74.08% torso-PCK@20 on
MM-Fi random_split (beats MultiFormer 72.25%). int4 weight payload ~20 KB.

The npz stores, per quantized Linear:  q::<name> (packed nibbles, int4) + s::<name> (scale),
and f::<name> (fp16 copy of every param). Two ways to load:

  # (a) fast path — fp16 weights already encode the int4-quantized values (baked):
  import numpy as np, torch
  from model_micro import Micro
  z = np.load("pose_micro_int4.npz")
  sd = {k[3:]: torch.tensor(z[k].astype('float32')) for k in z.files if k.startswith('f::')}
  net = Micro(na=3); net.load_state_dict(sd); net.eval()

  # (b) true int4 path — unpack nibbles * scale (for an actual int4 runtime):
  def unpack(name):
      nib = z['q::'+name]; s = float(z['s::'+name])
      lo = (nib & 0xF).astype('int8'); hi = (nib >> 4).astype('int8')
      lo[lo > 7] -= 16; hi[hi > 7] -= 16
      import numpy as np
      q = np.empty(lo.size + hi.size, dtype='int8'); q[0::2] = lo; q[1::2] = hi
      return q.astype('float32') * s          # dequantized weights, reshape to the layer shape
"""

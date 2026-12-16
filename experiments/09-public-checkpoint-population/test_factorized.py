import torch
from torch import nn
from types import SimpleNamespace
from factorized_graft import *
torch.set_num_threads(1)
torch.manual_seed(0)
class Toy(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(13,8); self.mlp=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,8)); self.head=nn.Linear(8,13)
    def forward(self,input_ids,use_cache=False):
        x=self.emb(input_ids); return SimpleNamespace(logits=self.head(x+self.mlp(x)))
m=Toy(); orig=m.mlp; data=[collect(m,m,[{'input_ids':torch.randint(13,(1,8))} for _ in range(n)]) for n in [8,3,4]]
assert bytes_used(Context(128,128,8,8))==37408
assert bytes_used(native_qat(orig,4))==320
rows=run_layer(m,m,*data,[8],[8],2,10,1,.003,5,['mse','kl','hybrid'],lambda *a:None)
assert m.mlp is orig and all(p.grad is None for p in m.parameters())
assert len(rows['rows'])==7 and all(torch.isfinite(torch.tensor(r['nll'])) for r in rows['rows'])
print(json.dumps({r['arm']:{k:r[k] for k in ('bytes','nmse','kl','nll')} for r in rows['rows']},indent=2))

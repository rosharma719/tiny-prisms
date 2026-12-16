"""Cache real HF sublayer pairs, one model at a time. Manifest JSON list:
{"model": "...", "revision": "<full SHA>", "lineage":"...", "role":"train|test",
 "layers":[0,2], "docs":"path/to/natural.jsonl"}.
Lineage IDs must reflect common ancestors/runs; manually verify them.
"""
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--support-docs',type=int,default=160);p.add_argument('--query-docs',type=int,default=32);p.add_argument('--tokens',type=int,default=64);p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    from transformers import AutoModelForCausalLM,AutoTokenizer
    entries=json.loads(a.manifest.read_text())
    if any(e['role'] not in ('train','test') or not re.fullmatch('[0-9a-f]{40}',e['revision']) for e in entries):p.error('role and full pinned commit SHA required')
    if {e['lineage'] for e in entries if e['role']=='train'} & {e['lineage'] for e in entries if e['role']=='test'}:p.error('lineage leakage')
    a.out.mkdir(parents=True,exist_ok=True)
    for e in entries:
        docs=list(dict.fromkeys(json.loads(l)['text'] for l in Path(e['docs']).read_text().splitlines() if l.strip()))
        if len(docs)<a.support_docs+a.query_docs:raise ValueError('insufficient distinct docs')
        ix=np.random.default_rng(a.seed).permutation(len(docs))[:a.support_docs+a.query_docs]
        model=AutoModelForCausalLM.from_pretrained(e['model'],revision=e['revision'],use_safetensors=True,trust_remote_code=False).to(a.device).eval()
        tok=AutoTokenizer.from_pretrained(e['model'],revision=e['revision'],trust_remote_code=False)
        layers=model.gpt_neox.layers if hasattr(model,'gpt_neox') else model.transformer.h
        for l in e['layers']:
            name=e['model']+'@'+e['revision']+':'+str(l); path=a.out/(hashlib.sha256(name.encode()).hexdigest()[:20]+'.npz')
            if path.exists():raise FileExistsError(path)
            bank={}; captured=[]
            def hook(_,args,out):
                if not isinstance(out,torch.Tensor):raise ValueError('unsupported MLP output')
                captured.append((args[0].detach().float().cpu().reshape(-1,args[0].shape[-1]).numpy(),out.detach().float().cpu().reshape(-1,out.shape[-1]).numpy()))
            h=layers[l].mlp.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    for split,ids in [('support',ix[:a.support_docs]),('query',ix[a.support_docs:])]:
                        xs=[];ys=[];ds=[];hashes=[]
                        for j in ids:
                            inp=tok(docs[j],return_tensors='pt',truncation=True,max_length=a.tokens)
                            if inp['input_ids'].numel()<1:continue
                            captured.clear();model(**{k:v.to(a.device) for k,v in inp.items()},use_cache=False)
                            if len(captured)!=1:raise ValueError('expected one MLP call')
                            x,y=captured[0];xs.append(x);ys.append(y);ds.append(np.full(len(x),j));hashes.append(hashlib.sha256(docs[j].encode()).hexdigest())
                        bank.update({split+'/x':np.concatenate(xs),split+'/y':np.concatenate(ys),split+'/doc':np.concatenate(ds),split+'/doc_hashes':np.array(hashes)})
            finally:h.remove()
            bank['meta']=np.array(json.dumps(dict(e,name=name,layer=l)))
            np.savez_compressed(path,**bank); print(path,flush=True)
        del model
        if a.device.startswith('cuda'):torch.cuda.empty_cache()
if __name__=='__main__':main()

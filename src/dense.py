"""Local MiniLM retrieval with lossless WordPiece chunking and reusable vectors."""
import hashlib
import os
import numpy as np
from .dataset import ROOT, load_rows, retrieval_input
from .minilm_files import FOLDER, REVISION, ensure_model

CACHE=ROOT/".cache"/"embeddings"
CHUNK=254
VERSION=f"{REVISION}-user-v1-{CHUNK}-weighted"

def user_text(h):
    return "\n".join(m["content"] for m in h["messages"] if m["role"]=="user")

def texts_for(samples):
    texts=set()
    for s in samples:
        texts.add(s["query"])
        texts.update(map(user_text,s["memories"]))
    return sorted(texts)

def encode(texts):
    ensure_model()
    os.environ.setdefault("HF_HOME",str(ROOT/".cache"/"hf"))
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache"/"matplotlib"))
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch
    from transformers import AutoModel
    from tokenizers import Tokenizer
    torch.set_num_threads(min(5,os.cpu_count() or 1))
    tokenizer=Tokenizer.from_file(str(FOLDER/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    model,info=AutoModel.from_pretrained(str(FOLDER),local_files_only=True,
        use_safetensors=True,output_loading_info=True,trust_remote_code=False)
    missing=[k for k in info["missing_keys"] if "pooler" not in k]
    if missing or info.get("mismatched_keys"):
        raise ValueError(info)
    model.eval()
    cls,sep=[tokenizer.token_to_id(t) for t in ("[CLS]","[SEP]")]
    blocks=[]
    lengths=[]
    for i,t in enumerate(texts):
        ids=tokenizer.encode(t,add_special_tokens=False).ids
        if not ids:
            raise ValueError("Empty input")
        lengths.append(len(ids))
        for start in range(0,len(ids),CHUNK):
            blocks.append((i,[cls]+ids[start:start+CHUNK]+[sep]))
    blocks.sort(key=lambda pair:len(pair[1]))
    print(len(texts),"texts,",len(blocks),"blocks",flush=True)
    result=np.zeros((len(texts),384),dtype=np.float32)
    with torch.inference_mode():
        for start in range(0,len(blocks),32):
            batch=blocks[start:start+32]
            x=torch.nn.utils.rnn.pad_sequence([torch.tensor(b) for _,b in batch],
                                               batch_first=True,padding_value=0)
            mask=x.ne(0).long()
            hidden=model(input_ids=x,attention_mask=mask).last_hidden_state
            means=(hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
            for (idx,b),v in zip(batch,means.numpy()):
                result[idx]+=(len(b)-2)*v
            if start%1024==0:
                print(start,"/",len(blocks),flush=True)
    result/=np.linalg.norm(result,axis=1,keepdims=True)
    return result,np.array(lengths)

def vectors(samples,refresh=False):
    texts=texts_for(samples)
    key=hashlib.sha256((VERSION+"\0"+"\0".join(texts)).encode()).hexdigest()
    path=CACHE/(key+".npz")
    if refresh or not path.exists():
        z,lengths=encode(texts)
        CACHE.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp.npz")
        np.savez(tmp,z=z,lengths=lengths)
        tmp.replace(path)
    with np.load(path,allow_pickle=False) as data:
        z,lengths=data["z"],data["lengths"]
    if z.shape!=(len(texts),384) or not np.allclose(np.linalg.norm(z,axis=1),1,atol=1e-5):
        raise ValueError("Bad vector cache")
    meta=dict(version=VERSION,texts=len(texts),long_texts=int((lengths>CHUNK).sum()),
              tokens=int(lengths.sum()),blocks=int(((lengths+CHUNK-1)//CHUNK).sum()),
              sha256=hashlib.sha256(z.tobytes()).hexdigest())
    return dict(zip(texts,z)),meta

def rank(query,memories,emb):
    q=emb[query]
    scores=[(m["position"],float(q@emb[user_text(m)]),hashlib.sha256(user_text(m).encode()).digest())
            for m in memories]
    return [(pos,s) for pos,s,_ in sorted(scores,key=lambda item:(-item[1],item[2]))]

def recency(memories):
    return sorted(((h["position"],float(h["position"])) for h in memories),reverse=True)

if __name__=="__main__":
    print(vectors([retrieval_input(r) for r in load_rows()],refresh=True)[1])

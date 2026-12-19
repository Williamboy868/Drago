import glob,os,sys,json,pyarrow.parquet as pq
sys.path.insert(0,"src")
from pathlib import Path
from drago_shard import s1a_bible_overlap as b
from huggingface_hub import HfApi,hf_hub_download
from tokenizers import Tokenizer
R="williamboy868/drago-p1-data"
if __name__=="__main__":
    fs=HfApi().list_repo_files(R,repo_type="dataset")
    g=lambda p:[hf_hub_download(R,f,repo_type="dataset") for f in fs if f.startswith(p) and f.endswith(".parquet")]
    s1=g("final/source=fineweb2_twi/")+g("final/source=fineweb2_fat/")
    seen={os.path.basename(f):f for f in glob.glob("D:/drago_work/audit_s1*/heldout_audit/ia_akan_final/*.parquet")}
    ia=sorted(seen.values()); print("book files",len(ia))
    nrel=[(f,sum(b.is_religious(r) for r in pq.ParquetFile(f).read(columns=["provenance_tag","domain"]).to_pylist())) for f in ia]
    print("ia religious docs",sum(n for _,n in nrel),[(os.path.basename(f)[:40],n) for f,n in nrel if n])
    print("index files",len(s1),"ia",len(ia))
    import numpy as np
    def fh(f):
        o=[b.doc_hashes(r.get("text") or "") for r in pq.ParquetFile(f).read(columns=b.COLS).to_pylist() if b.is_religious(r)]
        return np.unique(np.concatenate(o)) if o else np.zeros(0,dtype=np.uint64)
    ix=np.unique(np.concatenate([fh(f) for f in s1+ia]))
    print("index",len(ix))
    tok=Tokenizer.from_file(hf_hub_download(R,"tokenizer/v0/vocab=40960/tokenizer.json",repo_type="dataset"))
    rows=[]
    for s in b.KEPT_SOURCES:
        for f in g(f"shards/s1a/final/source={s}/"):
            n=pq.read_schema(f).names; rows+=pq.read_table(f,columns=[c for c in b.COLS if c in n]).to_pylist()
    rep=b.scan(rows,ix,lambda t:len(tok.encode(t).ids)+2)
    import random
    rnd=random.Random(0); ctl=[]
    for f in s1+ia:
        for r in pq.ParquetFile(f).read(columns=b.COLS).to_pylist():
            if b.is_religious(r):
                w=(r["text"] or "").split(); 
                if len(w)>400: i=rnd.randrange(len(w)-300); ctl.append(dict(r,source="CONTROL_"+r["source"],provenance_tag="web",domain="",text=" ".join(w[i:i+300])))
    rnd.shuffle(ctl); c=b.scan(ctl[:300],ix,lambda t:len(t.split()))
    for s,p in c["per_source"].items(): print(s,"control docs",p["docs"],"found",p["overlap_docs"])
    print("max share kept sources",max(b.overlap_share(b.doc_hashes(r["text"] or ""),ix)[0] for r in rows))
    for m in rep["marker_docs"]: print("MARKER",json.dumps(m)[:300])
    for s,p in rep["per_source"].items(): print(s,json.dumps(p))

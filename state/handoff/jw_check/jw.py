import os,unicodedata,hashlib,json
from huggingface_hub import HfApi,hf_hub_download
import pyarrow.parquet as pq
R="williamboy868/drago-p1-data";T=os.environ["HF_TOKEN"];api=HfApi(token=T)
M=["jw.org","watchtower","watch tower","ɔwɛn-aban","yehowa adansefo","mmabun bisa sɛ"]
L=["afrikaans","albanian","amharic","arabic","armenian","bulgarian","cebuano","chichewa","croatian","czech","danish","dutch","efik","english","estonian","ewe","finnish","french"]
for p in("shards/s1a/final/source=madlad_ak","final/source=fineweb2_twi"):
    c={};un=[];seen=0;tt=0
    for e in api.list_repo_tree(R,p,repo_type="dataset",recursive=True):
        if not e.path.endswith(".parquet"): continue
        for r in pq.read_table(hf_hub_download(R,e.path,repo_type="dataset",token=T)).to_pylist():
            t=unicodedata.normalize("NFC",r["text"]).lower(); n=r["est_tokens"]; tt+=n; seen+=1
            s="jw" if any(m in t for m in M) or("kenkan wɔ" in t and sum(l in t for l in L)>=5) else "yehowa3" if t.count("yehowa")>=3 else "none"
            tag="tagged" if r["provenance_tag"] in("bible","jw_nwt","bible_web") else "untagged"
            a=c.setdefault((s,tag),[0,0]);a[0]+=1;a[1]+=n
            if s=="none" and tag=="untagged": un.append((hashlib.sha256(("drago-jw-v1|"+r["text_hash"]).encode()).hexdigest(),r["identifier"],r["text"]))
    print("##",p,"docs",seen,"est tokens",tt)
    for k,v in sorted(c.items()): print("  ",k,v[0],v[1],f"{100*v[1]/tt:.1f}%")
    un.sort()
    for h,i,t in un[:50]: print("   >",i[-60:],"|",t[:190].replace("\n"," / "))

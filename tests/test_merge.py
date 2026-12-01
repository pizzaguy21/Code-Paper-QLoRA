import sys, json, subprocess, numpy as np
sys.path.insert(0,'scripts')
from lora_io import Adapter, save_adapter, read_safetensors
rng=np.random.default_rng(0)
mods=["base_model.model.model.layers.0.self_attn.q_proj","base_model.model.model.layers.0.mlp.down_proj"]
shape={mods[0]:(48,32), mods[1]:(32,96)}   # (out,in)
def mk(path, r=8, alpha=16, seed=0):
    g=np.random.default_rng(seed); m={}
    for p in mods:
        o,i=shape[p]; m[p]={"A":g.standard_normal((r,i)).astype(np.float32)*.1,"B":g.standard_normal((o,r)).astype(np.float32)*.1}
    cfg={"r":r,"lora_alpha":alpha,"base_model_name_or_path":"toy","target_modules":["q_proj","down_proj"],"lora_dropout":0.05,"peft_type":"LORA"}
    # save_adapter forces alpha=r; write original alpha manually
    save_adapter(m,cfg,path,r); c=json.load(open(f"{path}/adapter_config.json")); c["lora_alpha"]=alpha; json.dump(c,open(f"{path}/adapter_config.json","w"))
for k in range(4): mk(f"test_tmp/a{k}", seed=k)
ads=[Adapter(f"test_tmp/a{k}") for k in range(4)]
assert abs(ads[0].scale-2.0)<1e-9
w=np.array([.4,.3,.2,.1])
def run(*extra):
    subprocess.check_call([sys.executable,"scripts/14_merge_adapters.py","--adapters",*[f"test_tmp/a{k}" for k in range(4)],*extra])
# 1) exactness of concatenation
run("--weights",*map(str,w),"--method","weighted","--out","test_tmp/m_w")
m=Adapter("test_tmp/m_w"); assert m.r==32 and m.scale==1.0
for p in mods:
    ref=sum(wi*a.dense(p) for wi,a in zip(w,ads))
    err=np.abs(m.dense(p)-ref).max(); print("concat max err",p.split('.')[-1],err); assert err<1e-6
# 2) compress to rank 8 equals best rank-8 approx
run("--weights",*map(str,w),"--method","weighted","--compress-rank","8","--out","test_tmp/m_c8")
c=Adapter("test_tmp/m_c8"); assert c.r==8
for p in mods:
    ref=sum(wi*a.dense(p) for wi,a in zip(w,ads)); U,S,Vt=np.linalg.svd(ref,full_matrices=False)
    best=(U[:,:8]*S[:8])@Vt[:8]; err=np.abs(c.dense(p)-best).max(); print("compress vs EY",err); assert err<1e-5
    full_err=np.linalg.norm(ref-c.dense(p))/np.linalg.norm(ref); print("rel err rank8 of rank32:",round(full_err,3))
# 3) naive differs from exact
run("--weights",*map(str,w),"--method","naive_ab","--out","test_tmp/m_n")
n=Adapter("test_tmp/m_n")
for p in mods:
    ref=sum(wi*a.dense(p) for wi,a in zip(w,ads)); print("naive rel dev from exact:",round(np.linalg.norm(n.dense(p)-ref)/np.linalg.norm(ref),3))
# 4) ties runs
run("--method","ties","--compress-rank","8","--out","test_tmp/m_t"); t=Adapter("test_tmp/m_t"); assert t.r==8; print("ties ok",t.dense(mods[0]).shape)
# 5) uniform with default weights
run("--method","weighted","--out","test_tmp/m_u"); u=Adapter("test_tmp/m_u")
for p in mods: assert np.abs(u.dense(p)-sum(a.dense(p) for a in ads)/4).max()<1e-6
print("ALL OK")

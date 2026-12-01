import sys, json, importlib, numpy as np
sys.path.insert(0,'scripts')
from lora_io import save_adapter, Adapter
from common_ml import adapter_name, MAIN_LANGS, EXTRA_SOURCE
plan=importlib.import_module('18_run_plan')
model="Qwen/Qwen2.5-1.5B-Instruct"
mods=["base_model.model.model.layers.0.self_attn.q_proj","base_model.model.model.layers.0.mlp.down_proj"]
shape={mods[0]:(48,32), mods[1]:(32,96)}
for k,l in enumerate(MAIN_LANGS+EXTRA_SOURCE):
    g=np.random.default_rng(k); m={p:{"A":g.standard_normal((16,shape[p][1])).astype(np.float32)*.1,"B":g.standard_normal((shape[p][0],16)).astype(np.float32)*.1} for p in mods}
    d=plan.ADP/adapter_name(model,l,500,"cold",42,16)
    save_adapter(m,{"r":16,"base_model_name_or_path":model,"target_modules":["q_proj"],"peft_type":"LORA","lora_dropout":0.05},d,16)
    c=json.load(open(d/"adapter_config.json")); c["lora_alpha"]=32; json.dump(c,open(d/"adapter_config.json","w"))
# fake CKA matrix
langs=MAIN_LANGS+EXTRA_SOURCE; M=np.random.default_rng(5).uniform(.3,.9,(6,6)); M=(M+M.T)/2; np.fill_diagonal(M,1)
(plan.SIM/"cka_base.json").write_text(json.dumps({"name":"cka_base","langs":langs,"matrix":M.tolist()}))
jobs=[j for j in plan.build_jobs(model) if j.jid.startswith("merge:javanese") and j.stage in("D","E")]
for j in jobs:
    assert j.status()=="READY",(j.jid,j.status()); j.run()
    a=Adapter(j.done.parent); print(j.jid,"-> rank",a.r, json.load(open(j.done.parent/"merge_meta.json"))["weights"])

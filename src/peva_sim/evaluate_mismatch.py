"""Evaluate on mismatch scenarios."""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from .mismatch_pool import MismatchTargetsPool
from .formal_mappo import FormalMAPPO,features

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--inventory",required=True)
    p.add_argument("--n-targets",type=int,required=True,choices=[2,5])
    p.add_argument("--out",required=True)
    p.add_argument("--episodes",type=int,default=100)
    a=p.parse_args()
    
    ck=torch.load(a.checkpoint,map_location="cpu")
    meta_args=ck["args"]
    
    env=MismatchTargetsPool(a.inventory,a.n_targets)
    cfg=env.cfg
    use_pvf=meta_args.get("pvf",False)
    anchor_str=float(meta_args.get("pvf_anchor_strength",0.))
    obs_dim=features(env.reset(0)[0],cfg,use_pvf,anchor_str>0).shape[-1]
    
    agent=FormalMAPPO(obs_dim,2,cfg.n_uavs,meta_args["hidden_dim"],"cpu",
                      anchor_strength=anchor_str,anchor_angle_deg=meta_args.get("pvf_anchor_angle_deg",15.),
                      anchor_targets=3)
    agent.load_state_dict(ck["agent"])
    agent.eval()
    
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    results=[]
    for ep in range(a.episodes):
        obs,info=env.reset(ep*1000)
        done=False; ret=0; hiddens=[agent.actor.initial_hidden(1) for _ in range(cfg.n_uavs)]
        while not done:
            feats=np.stack([features(obs[i],cfg,use_pvf,anchor_str>0) for i in range(cfg.n_uavs)])
            with torch.no_grad():
                acts,hiddens,_=agent.act(torch.from_numpy(feats).unsqueeze(1).float(),hiddens,deterministic=True)
            obs,r,term,trunc,info=env.step(acts.squeeze(1).numpy())
            ret+=r; done=term or trunc
        results.append({"episode":ep,"return":ret,"info":info})
        if (ep+1)%10==0:
            print(f"ep{ep+1}/{a.episodes} discovery={np.mean([x['info']['discovery_rate'] for x in results]):.3f}")
    
    env.close()
    summary={"episodes":a.episodes,"mean_return":float(np.mean([x["return"] for x in results])),
             "success_rate":float(np.mean([x["info"]["all_found_rate"] for x in results])),
             "discovery_rate":float(np.mean([x["info"]["discovery_rate"] for x in results])),
             "survival_score":float(np.mean([x["info"]["survival_score"] for x in results]))}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    with open(out/"episodes.jsonl","w") as f:
        for r in results: f.write(json.dumps(r)+"\n")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()

"""Standalone BC training — no project imports needed. Run from project root."""
import json, os, random, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

OUT_DIR = os.path.join(os.path.dirname(__file__), "multilora_rl_system")
FEAT_DIM = 5
MAX_STEPS = 20.0

class LoRASchedulerBC(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.ReLU(),
            nn.Linear(hidden, 1),
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

def feats(jobs_state, avail_ids):
    out = []
    for i in avail_ids:
        j = jobs_state[i]
        rem = j["total_steps"] - j["steps_done"]
        out.append([rem/MAX_STEPS, j["total_steps"]/MAX_STEPS,
                    j["steps_done"]/MAX_STEPS,
                    1.0 if j["total_steps"] <= 4 else 0.0,
                    j["arrival_step"]/60.0])
    return torch.tensor(out, dtype=torch.float32)

def pick_srpt(avail_ids, js):
    return min(avail_ids, key=lambda i: (js[i]["total_steps"]-js[i]["steps_done"], i))

def simulate_episode(nl, ns, ls_range, ss_range, arr_range):
    steps = [random.randint(*ls_range) for _ in range(nl)] + \
            [random.randint(*ss_range) for _ in range(ns)]
    arr   = random.randint(*arr_range)
    js = [{"id":i,"total_steps":steps[i],"steps_done":0,
            "completed":False,"arrival_step":0 if i<nl else arr}
           for i in range(nl+ns)]
    decisions, gstep = [], 0
    while not all(j["completed"] for j in js):
        av = [j["id"] for j in js if not j["completed"] and j["arrival_step"]<=gstep]
        if not av: av = [j["id"] for j in js if not j["completed"]]
        if not av: break
        f = feats(js, av)
        sel = pick_srpt(av, js)
        decisions.append((f, av.index(sel)))
        js[sel]["steps_done"] += 1; gstep += 1
        if js[sel]["steps_done"] >= js[sel]["total_steps"]:
            js[sel]["completed"] = True
    return decisions

print("Generating data...", flush=True)
random.seed(42); torch.manual_seed(42)
data = []
for _ in range(2000):
    data += simulate_episode(random.randint(1,6), random.randint(1,6),
                             (5,15),(1,4),(0,4))
print(f"  {len(data):,} decisions", flush=True)

# --- collate ---
max_n = max(f.shape[0] for f,_ in data)
N = len(data)
pf = torch.zeros(N, max_n, FEAT_DIM)
pt = torch.zeros(N, dtype=torch.long)
pl = torch.zeros(N, dtype=torch.long)
for i,(f,t) in enumerate(data):
    n=f.shape[0]; pf[i,:n]=f; pt[i]=t; pl[i]=n

print(f"BC training ({N:,} decisions, 15 epochs)...", flush=True)
model = LoRASchedulerBC(); opt = optim.Adam(model.parameters(), lr=3e-3)
BS = 512
for ep in range(15):
    perm = torch.randperm(N); tot=0.; nc=0
    for s in range(0, N, BS):
        ix=perm[s:s+BS]; bf=pf[ix]; bt=pt[ix]; bl=pl[ix]; B=bf.shape[0]
        mn=bf.shape[1]; flat=bf.view(B*mn,FEAT_DIM)
        sc = model(flat).view(B,mn)
        mask = torch.arange(mn).unsqueeze(0)>=bl.unsqueeze(1)
        sc = sc.masked_fill(mask,float("-inf"))
        loss=F.cross_entropy(sc,bt); opt.zero_grad(); loss.backward(); opt.step()
        nc+=(sc.argmax(1)==bt).sum().item(); tot+=loss.item()*B
    if (ep+1)%5==0 or ep==0:
        print(f"  Epoch {ep+1:2d}/15  loss={tot/N:.4f}  acc={nc/N*100:.1f}%", flush=True)

ckpt = os.path.join(OUT_DIR,"lora_scheduler_bc.pt")
torch.save({"model_state_dict":model.state_dict(),"feat_dim":FEAT_DIM,"max_steps":MAX_STEPS}, ckpt)
print(f"Saved checkpoint → {ckpt}", flush=True)

# --- simulate staggered workload with BC model ---
LONG, SHORT, ARR = 12, 3, 2
js2 = [{"id":i,"total_steps":LONG if i<4 else SHORT,"steps_done":0,
         "completed":False,"arrival_step":0 if i<4 else ARR,
         "job_type":"long" if i<4 else "short"} for i in range(8)]
model.eval(); log=[]; gstep=0
while not all(j["completed"] for j in js2):
    av=[j["id"] for j in js2 if not j["completed"] and j["arrival_step"]<=gstep]
    if not av: av=[j["id"] for j in js2 if not j["completed"]]
    if not av: break
    f=feats(js2,av)
    with torch.no_grad(): sc=model(f); sel=av[sc.argmax().item()]
    rem=js2[sel]["total_steps"]-js2[sel]["steps_done"]
    log.append({"global_step":gstep,"selected_job":sel,
                 "selected_job_type":js2[sel]["job_type"],"remaining_before":rem})
    js2[sel]["steps_done"]+=1; gstep+=1
    if js2[sel]["steps_done"]>=js2[sel]["total_steps"]: js2[sel]["completed"]=True

seq=[p["selected_job"] for p in log]
swaps=sum(1 for i in range(1,len(seq)) if seq[i]!=seq[i-1])
print(f"RL decision sequence: {seq}", flush=True)
print(f"Adapter swaps: {swaps}", flush=True)

out=os.path.join(OUT_DIR,"policy_stag_rl.json")
with open(out,"w") as fh: json.dump(log,fh,indent=2)
print(f"Saved → {out}", flush=True)

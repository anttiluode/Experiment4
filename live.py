"""Live local embodied explorer. See LIVE.md."""
import argparse
import base64
import io
import json
import math
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn

from buddy.brain import load
from painter import Painter
from buddy.qwen import out_tensor, replace_out, resid_module


def unit(x):
    return F.normalize(x.float(), dim=-1)


A = torch.tensor([
    [0.0, 0.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [0.7, 0.7],
    [0.7, -0.7],
])
NAMES = ["wait", "forward", "back", "right", "left", "forward right", "forward left"]
OPPOSITE = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5}


class Room:
    def __init__(self, photos):
        self.photos = photos
        n = len(photos)
        self.objects = [
            (3.4 * math.sin(i * 2 * math.pi / n), 3.4 * math.cos(i * 2 * math.pi / n), p)
            for i, p in enumerate(photos)
        ]
        self.pose = np.zeros(3)

    @staticmethod
    def step_pose(pose, a):
        x, z, y = float(pose[0]), float(pose[1]), float(pose[2])
        y += float(a[1]) * 0.24
        x += math.sin(y) * float(a[0]) * 0.28
        z += math.cos(y) * float(a[0]) * 0.28
        return np.array([x, z, y])

    def valid_pose(self, pose):
        x,z=pose[:2]
        return all((x-X)**2+(z-Z)**2 >= .85**2 for X,Z,_ in self.objects)

    def can_move(self, candidate):
        # Permit escape from legacy overlapping canvases, but never deepen overlap.
        for X,Z,_ in self.objects:
            old=(self.pose[0]-X)**2+(self.pose[1]-Z)**2
            new=(candidate[0]-X)**2+(candidate[1]-Z)**2
            if new < .85**2 and new < old-1e-9: return False
            if new < .85**2 and old >= .85**2: return False
        return True

    def spawn(self):
        for radius in np.arange(0,100,.5):
            for angle in np.linspace(0,2*math.pi,32,endpoint=False):
                pose=np.array([radius*math.sin(angle),radius*math.cos(angle),angle])
                if self.valid_pose(pose): return pose
        raise RuntimeError("No safe spawn found")

    def move(self, a):
        candidate=self.step_pose(self.pose,a)
        if self.can_move(candidate):
            self.pose=candidate

    def frame(self, pose=None, *, ids=False):
        pose = self.pose if pose is None else pose
        im = Image.new("RGB", (224, 224), (125, 155, 175))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 112, 224, 224), fill=(115, 105, 90))
        if ids: im = Image.new("I", (224,224), -1)
        x, z, y = pose
        c, s = math.cos(y), math.sin(y)
        visible = []
        for index,(X, Z, p) in enumerate(self.objects):
            dx, dz = X - x, Z - z
            u, v = c * dx - s * dz, s * dx + c * dz
            if v > 0.25:
                visible.append((v, u, p, index))
        for v, u, p, index in sorted(visible, key=lambda t: -t[0]):
            size = max(1, min(300, int(130 / v)))
            left = int(112 + 115 * u / v - size / 2)
            top = 112 - size // 2
            if left < 224 and left + size > 0:
                if ids:
                    im.paste(index, (left, top, left+size, top+size))
                    continue
                im.paste(p.resize((size, size)), (left, top))
        return im


class Eye:
    def __init__(self, dev):
        from transformers import AutoImageProcessor, ViTForImageClassification

        name = "facebook/deit-small-patch16-224"
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = (
            ViTForImageClassification.from_pretrained(name, attn_implementation="eager")
            .to(dev)
            .eval()
            .requires_grad_(False)
        )
        self.dev = dev
        self.layer = 9

    @torch.no_grad()
    def state(self, ims):
        x = self.proc(images=ims, return_tensors="pt").pixel_values.to(self.dev)
        h = self.model.vit.embeddings(x)
        for b in self.model.vit.encoder.layer[: self.layer]:
            h = b(h)
            h = h[0] if isinstance(h, tuple) else h
        return h

    def encode_batch(self, ims, batch_size=32):
        out = []
        for i in range(0, len(ims), batch_size):
            out.append(self.state(ims[i : i + batch_size])[:, 1:].mean(1).float())
        return torch.cat(out, dim=0)

    def encode(self, im):
        return self.encode_batch([im])[0]

    def grads(self, im, ids):
        h = self.state([im])
        delta = torch.zeros(h.shape[-1], device=self.dev, requires_grad=True)
        z = torch.cat([h[:, :1], h[:, 1:] + delta], 1)
        for b in self.model.vit.encoder.layer[self.layer :]:
            z = b(z)
            z = z[0] if isinstance(z, tuple) else z
        scores = self.model.classifier(self.model.vit.layernorm(z)[:, 0])[0, ids]
        rows = []
        for batch in scores.split(8):
            rows.append(
                torch.autograd.grad(
                    batch,
                    delta,
                    torch.eye(len(batch), device=self.dev),
                    is_grads_batched=True,
                    retain_graph=True,
                )[0]
            )
        return torch.cat(rows).detach()


class ForwardNet(nn.Module):
    """Low-rank action-conditioned visual delta predictor."""

    def __init__(self, d, n_actions, hidden=48):
        super().__init__()
        self.enc = nn.Linear(d, hidden)
        self.act = nn.Linear(n_actions, hidden, bias=False)
        self.dec = nn.Linear(hidden, d)

    def forward(self, x_norm, a_onehot):
        return self.dec(F.gelu(self.enc(x_norm) + self.act(a_onehot)))


def fit(q, v):
    q, v = unit(q), unit(v)
    q = q - q.mean(0)
    v = v - v.mean(0)
    u, s, w = torch.linalg.svd(q.T @ v, full_matrices=False)
    k = int((s > s.max() * 1e-5).sum())
    return u[:, :k] @ w[:k]


def jpg(im):
    b = io.BytesIO()
    im.save(b, format="JPEG")
    return base64.b64encode(b.getvalue()).decode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photos", default="photos")
    p.add_argument("--samples", type=int, default=480)
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pack", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lookahead", choices=("exact", "learned"), default="exact")
    p.add_argument("--eye_gain", type=float, default=0.12)
    p.add_argument("--novelty", type=float, default=0.12)
    p.add_argument("--sensory-layer", type=int, default=4)
    p.add_argument("--world", default="world")
    p.add_argument("--no-paint", action="store_true")
    p.add_argument("--max_canvases", type=int, default=100)
    p.add_argument("--paint_cooldown", type=float, default=60)
    p.add_argument("--no-radar",action="store_true",help="Omit partner telemetry from language and action availability")
    p.add_argument("--paint-pairs",action="store_true",help="Save same-seed control outside the gallery")
    p.add_argument("--probe",metavar="DIR",help="Evaluate labeled images and exit")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    paths = [
        x for x in sorted(Path(a.photos).glob("*"))
        if x.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
    ]
    if len(paths) < 4:
        raise SystemExit("Put at least four real object photos in photos/ (jpg/png).")
    photos = [Image.open(x).convert("RGB").resize((224, 224)) for x in paths]

    world = Path(a.world); world.mkdir(exist_ok=True)
    room = Room(photos)
    if (world/"positions.json").exists():
        for i,(x,z) in enumerate(json.loads((world/"positions.json").read_text())):
            saved=world/f"canvas_{i}.png"
            if saved.exists():
                item=(x,z,Image.open(saved).convert("RGB"))
                if i<len(room.objects): room.objects[i]=item
                elif i==len(room.objects): room.objects.append(item)
    eye = Eye(a.device)

    # 1. Batched motor babbling for room centering and learned forward predictor
    n_samples = max(60, a.samples)
    before_ims, after_ims, act_idx = [], [], []
    for i in range(n_samples):
        room.pose = np.array([*np.random.uniform(-2.2, 2.2, 2), np.random.uniform(-math.pi, math.pi)])
        j = random.randrange(1, len(A))
        before_ims.append(room.frame())
        room.move(A[j])
        after_ims.append(room.frame())
        act_idx.append(j)
    print(f"encoding {n_samples} babble transitions...", flush=True)
    X = eye.encode_batch(before_ims)
    W = eye.encode_batch(after_ims)
    Y = W - X
    J = torch.tensor(act_idx, device=a.device, dtype=torch.long)
    U_oh = F.one_hot(J, num_classes=len(A)).float()

    center = X.mean(0)
    scale = (X - center).square().mean().sqrt().clamp_min(1e-3)
    net = ForwardNet(X.shape[1], len(A), hidden=48).to(a.device)

    def pred_delta(x, a_onehot):
        return net((x - center) / scale, a_onehot) * scale

    cut = int(len(X) * 0.8)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.05)
    for _ in range(500):
        ix = torch.randint(cut, (min(64, cut),), device=a.device)
        loss = (pred_delta(X[ix], U_oh[ix]) - Y[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        mse = float((pred_delta(X[cut:], U_oh[cut:]) - Y[cut:]).square().mean())
        zero = float(Y[cut:].square().mean())
    print(f"forward MSE {mse:.4f} (zero baseline {zero:.4f})", flush=True)

    # 2. Load Qwen + J-lens pack and fit DeiT <-> Qwen Procrustes bridge
    brain = load(a.pack, a.device, "bfloat16" if a.device == "cuda" else "float32")
    # Fit a separate early-layer causal word lens from final logits, using neutral contexts.
    # The existing pack rotation targets a later channel, not early sensory layers.
    sd_lab = brain.reader.sd.clamp_min(brain.reader.sd.median())

    bad_ids = []
    for tok_str in ("<think>", "</think>", "<|im_start|>"):
        tid = brain.tok.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(brain.tok, "unk_token_id", None):
            bad_ids.append([tid])

    pairs = {}
    for i, label in eye.model.config.id2label.items():
        for w in label.lower().split(","):
            w = w.strip()
            if w.isalpha() and len(brain.tok.encode(" "+w,add_special_tokens=False))==1 and w in brain.reader.index and w not in pairs:
                pairs[w] = int(i)
                break
    words = list(pairs)
    ids = list(pairs.values())
    if len(words) < 20:
        raise RuntimeError("Too few anchors")

    V = torch.stack([eye.grads(im, ids) for im in photos[:8]]).mean(0)
    Q = torch.stack([brain.reader.V[brain.reader.index[w]].float() for w in words])
    early_rows=[]
    for prompt in ("The object is", "I noticed something", "There is a picture of"):
        t=brain.tok(prompt,return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad(): h=brain.model.model(input_ids=t,output_hidden_states=True,use_cache=False).hidden_states[a.sensory_layer].detach()
        delta=torch.zeros(h.shape[-1],device=a.device,dtype=h.dtype,requires_grad=True)
        def early_hook(mod,args,o): return replace_out(o,out_tensor(o)+delta)
        handle=resid_module(brain.model,a.sensory_layer).register_forward_hook(early_hook)
        try:
            logits=brain.model(input_ids=t,use_cache=False).logits[0,-1].float()
            token_ids=[brain.tok.encode(" "+w,add_special_tokens=False)[-1] for w in words]
            rows=[]
            for batch in logits[token_ids].split(8):
                rows.append(torch.autograd.grad(batch,delta,torch.eye(len(batch),device=a.device),is_grads_batched=True,retain_graph=True)[0].float())
            early_rows.append(torch.cat(rows).detach())
        finally: handle.remove()
    E=torch.stack(early_rows).mean(0)
    ix = torch.randperm(len(words), device=a.device)
    cut = int(0.8 * len(words))
    tr, te = ix[:cut], ix[cut:]
    if a.probe:
        files=sorted(f for f in Path(a.probe).iterdir() if f.suffix.lower() in (".png",".jpg",".jpeg",".webp"))
        labels=[f.stem.split("_")[0].lower() for f in files]
        unknown=set(labels)-set(words)
        if unknown or len(set(labels))<2:
            raise SystemExit(f"Need at least two distinct supported labels. Unknown {unknown}. Available: "+", ".join(words))
        held=set(labels)
        tr,te=[torch.tensor([i for i,w in enumerate(words) if (w in held)==flag],device=a.device) for flag in (False,True)]
        if len(tr)<20: raise SystemExit("Leave at least 20 anchors for training")
    R = fit(Q[tr], V[tr])
    S = fit(Q[tr], V[tr[torch.randperm(len(tr), device=a.device)]])
    ER=fit(E[tr],V[tr]); ES=fit(E[tr],V[tr[torch.randperm(len(tr),device=a.device)]])
    qm = unit(Q[tr]).mean(0)
    vm = unit(V[tr]).mean(0)

    def bridge_score(M):
        return float((unit((unit(Q[te]) - qm) @ M) * unit(unit(V[te]) - vm)).sum(1).mean())

    metrics = dict(
        lookahead=a.lookahead,
        forward_mse=round(mse, 5),
        zero_mse=round(zero, 5),
        anchors=len(words),
        sensory_layer=a.sensory_layer,
        sensory_real=float((unit((unit(E[te])-unit(E[tr]).mean(0))@ER)*unit(unit(V[te])-unit(V[tr]).mean(0))).sum(1).mean()),
        sensory_shuffled=float((unit((unit(E[te])-unit(E[tr]).mean(0))@ES)*unit(unit(V[te])-unit(V[tr]).mean(0))).sum(1).mean()),
        heldout_real=round(bridge_score(R), 4),
        heldout_shuffled=round(bridge_score(S), 4),
    )
    print(metrics, flush=True)

    if a.probe:
        # Compare correct labels with other images under exactly the same text.
        t=brain.tok("This photograph shows a",return_tensors="pt").input_ids.to(a.device)
        @torch.no_grad()
        def read(push=None):
            def hook(mod,args,o): return replace_out(o,out_tensor(o)+push.to(out_tensor(o)))
            handle=resid_module(brain.model,a.sensory_layer).register_forward_hook(hook) if push is not None else None
            try: return brain.model(input_ids=t,use_cache=False).logits[0,-1,token_ids].float()
            finally:
                if handle: handle.remove()
        base=read()
        rows=[]
        for f,label in zip(files,labels):
            v=eye.encode(Image.open(f).convert("RGB").resize((224,224)))
            row={"file":f.name,"label":label}
            for name,matrix in (("real",ER),("shuffled",ES)):
                diff=read(unit((v-center)@matrix.T)*float(brain.hbar)*a.eye_gain)-base
                row[name]={w:float(diff[words.index(w)]) for w in sorted(held)}
            rows.append(row)
        for name in ("real","shuffled"):
            margins=[]
            for w in sorted(held):
                same=[r[name][w] for r in rows if r["label"]==w]
                other=[r[name][w] for r in rows if r["label"]!=w]
                margins.append(float(np.mean(same)-np.mean(other)))
            metrics[name+"_matched_minus_other"]=float(np.mean(margins))
        result=dict(metrics=metrics,rows=rows,seed=a.seed,gain=a.eye_gain)
        (world/"probe.json").write_text(json.dumps(result,indent=2))
        print(metrics)
        return

    painter = None if a.no_paint else Painter(brain, words, a.device)
    if painter: metrics["sdxl_alignment"] = painter.metrics
    last_paint = -1e9
    paint_count = sum(1 for _ in (world/"paint.jsonl").open(encoding="utf8")) if (world/"paint.jsonl").exists() else 0
    vote_mean = {}


    # Separate runtime minds; one shared, sequentially used frozen model.
    class Mind:
        def __init__(self,name,pose,color):
            self.name=name; self.pose=np.array(pose,dtype=float); self.color=color
            self.history=[]; self.inbox=[]; self.trail=[self.pose.tolist()]
            self.fatigue=torch.zeros_like(center); self.goal=torch.zeros_like(center)
            self.thought=""; self.action="wait"; self.intent="roam"; self.vote={}; self.vote_mean={}; self.lift={}; self.last_mode=None
            self.last_paint=-1e9; self.last_speech=-1e9; self.nudge=""
            self.gist=None; self.frame=""; self.seeing=[]; self.expected=None; self.attended=None; self.novelty=0.; self.gate=False; self.motor_scores=[]

    def spawn_side(sign):
        for radius in (2.,2.5,1.5,3.,4.,5.,6.,8.):
            for offset in (0.,1.,-1.,2.,-2.):
                p=np.array([sign*radius,offset,sign*math.pi/2])
                if room.valid_pose(p): return p
        raise RuntimeError("No safe side spawn")
    first=spawn_side(-1)
    second=spawn_side(1)
    minds=[Mind("A",first,"#438ad0"),Mind("B",second,"#d49a45")]
    sprites={}
    for m in minds:
        im=Image.new("RGB",(96,96),(125,155,175)); d=ImageDraw.Draw(im)
        d.ellipse((30,5,66,41),fill=m.color); d.rounded_rectangle((20,42,76,94),radius=12,fill=m.color)
        d.text((43,53),m.name,fill="white"); sprites[m.name]=im
    def sense(m,other,pose=None):
        x,z,y=m.pose if pose is None else pose
        dx,dz=other.pose[:2]-[x,z]
        bearing=math.atan2(math.sin(math.atan2(dx,dz)-y),math.cos(math.atan2(dx,dz)-y))
        dist=float(math.hypot(dx,dz))
        direction="ahead" if abs(bearing)<.35 else "behind" if abs(bearing)>2.35 else "right" if bearing>0 else "left"
        depth=math.sin(y)*dx+math.cos(y)*dz
        u=math.cos(y)*dx-math.sin(y)*dz
        visible=bool((view(m,other,pose,ids=True)==len(room.objects)).any())
        return dict(distance=round(dist,2),bearing=round(math.degrees(bearing),1),direction=direction,visible=visible)
    def view(m,other,pose=None,ids=False):
        # Render the other body using the same perspective and depth sorting as paintings.
        room.objects.append((*other.pose[:2],sprites[other.name]))
        try:
            im=room.frame(m.pose if pose is None else pose,ids=ids)
            return np.asarray(im) if ids else im
        finally: room.objects.pop()
    def safe(m,other,pose):
        room.pose=m.pose
        return room.can_move(pose) and np.linalg.norm(pose[:2]-other.pose[:2])>=.65
    def context(m,other):
        q=sense(m,other)
        info="" if a.no_radar else (f"Instrument reading for {other.name}: {q['distance']:.1f} units, "
                f"{q['direction']} ({q['bearing']:.0f} degrees), "
                + ("visible." if q["visible"] else "not visible."))
        return (f"I am {m.name}. My last movement was {m.action}. "
                + info + " My recent private thoughts: "+" ".join(m.history[-2:])
                + "\nRecent heard speech: "+" | ".join(m.inbox[-4:])
                + "\n"+m.nudge)
    @torch.no_grad()
    def generate(prompt,push=None,n=36):
        ids=brain.tok(prompt,return_tensors="pt").input_ids.to(a.device)
        handle=None
        if push is not None:
            def hook(mod,args,o):
                return replace_out(o,out_tensor(o)+push.to(out_tensor(o).dtype))
            handle=resid_module(brain.model,a.sensory_layer).register_forward_hook(hook)
        try:
            kw=dict(max_new_tokens=n,do_sample=True,temperature=.8,top_p=.9,repetition_penalty=1.18,no_repeat_ngram_size=4,
                    attention_mask=torch.ones_like(ids),pad_token_id=brain.tok.eos_token_id,use_cache=False)
            if bad_ids: kw["bad_words_ids"]=bad_ids
            out=brain.model.generate(ids,**kw)
            h=brain.model.model(input_ids=out,output_hidden_states=True,use_cache=False).hidden_states[brain.l_read][0].float()
            start=ids.shape[1]
            gist=(h[start:] if out.shape[1]>start else h).mean(0)-brain.mu
            return brain.tok.decode(out[0,start:],skip_special_tokens=True).strip(),gist
        finally:
            if handle: handle.remove()
    @torch.no_grad()
    def vote(prompt,options,push=None):
        scores=[]
        prefix=brain.tok.encode(prompt.rstrip(),add_special_tokens=False)
        for option in options:
            ids=brain.tok.encode(prompt.rstrip()+" "+option,add_special_tokens=False)
            k=0
            while k<min(len(prefix),len(ids)) and prefix[k]==ids[k]: k+=1
            t=torch.tensor([ids],device=a.device)
            handle=None
            if push is not None:
                def hook(mod,args,o): return replace_out(o,out_tensor(o)+push.to(out_tensor(o).dtype))
                handle=resid_module(brain.model,a.sensory_layer).register_forward_hook(hook)
            try: lp=brain.model(input_ids=t,use_cache=False).logits[0,k-1:-1].float().log_softmax(-1)
            finally:
                if handle: handle.remove()
            scores.append(float(lp.gather(1,t[0,k:,None]).mean()))
        return dict(zip(options,torch.tensor(scores).softmax(0).tolist()))
    lock=threading.Lock()
    state=dict(mode="real",paused=False,auto_paint=True,auto_speech=True,agents=[],speech=[],objects=[],metrics=metrics,step=0,status="Ready")
    pending={}
    page=Path(__file__).with_name("live.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=="/": data,typ=page,"text/html"
            elif self.path=="/state":
                with lock: data=json.dumps(state).encode()
                typ="application/json"
            else: self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type",typ); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if self.path!="/control": self.send_error(404); return
            try:
                n=int(self.headers.get("Content-Length",0))
                if not 0<n<=4096: raise ValueError()
                d=json.loads(self.rfile.read(n))
                with lock:
                    for k in ("paused","auto_paint","auto_speech"):
                        if k in d: state[k]=bool(d[k])
                    if d.get("mode") in ("real","shuffled","blind","zero"): state["mode"]=d["mode"]
                    if d.get("agent") in ("A","B"): pending[d["agent"]]=d
                self.send_response(204); self.end_headers()
            except Exception: self.send_error(400)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print("Open http://127.0.0.1:"+str(a.port),flush=True)
    speech=[]; tick=0
    def snapshot():
        return [dict(name=m.name,color=m.color,pose=m.pose.tolist(),trail=m.trail,
                     thought=m.thought,action=m.action,intent=m.intent,vote=m.vote,lift=m.lift,
                     frame=jpg(view(m,minds[1-i])),sense=sense(m,minds[1-i]),heard=m.inbox[-4:],
                     seeing=m.seeing,novelty=m.novelty,gate=m.gate,motor_scores=m.motor_scores) for i,m in enumerate(minds)]
    try:
        while True:
            with lock:
                paused=state["paused"]; mode=state["mode"]; auto_paint=state["auto_paint"]; auto_speech=state["auto_speech"]
            if paused: time.sleep(.15); continue
            for i,m in enumerate(minds):
                other=minds[1-i]
                with lock: cmd=pending.pop(m.name,{})
                if "nudge" in cmd: m.nudge=str(cmd["nudge"])[:300]
                if m.last_mode!=mode:
                    m.vote_mean.clear(); m.last_mode=mode
                if m.intent=="approach" and sense(m,other)["distance"]<=1.8:
                    m.intent="stay"
                before=sense(m,other); choice=None; utterance=None
                im=view(m,other); v=eye.encode(im)
                M=S if mode=="shuffled" else R
                residual=v-(m.expected if m.expected is not None else center)
                change=v-(m.attended if m.attended is not None else center)
                m.novelty=max(float(residual.norm()/(v-center).norm().clamp_min(1e-3)),float(change.norm()/(v-center).norm().clamp_min(1e-3)))
                m.gate=m.novelty>=a.novelty and mode not in ("blind","zero")
                if tick%3==0 or cmd or m.gist is None or m.gate:
                    prompt=context(m,other)
                    EM=ES if mode=="shuffled" else ER
                    signal=residual if residual.norm()>change.norm() else change
                    push=unit(signal@EM.T)*float(brain.hbar)*a.eye_gain*min(1.,m.novelty) if m.gate else None
                    if m.gate: m.attended=v.detach().clone()
                    m.thought,m.gist=generate(prompt+"\nMy next private thought:",push)
                    m.history=(m.history+[m.thought])[-4:]
                    m.goal=unit((unit(m.gist)-qm)@M)
                    m.seeing=[words[k] for k in (unit(Q)@unit(m.gist)).topk(5).indices.tolist()]
                    options=["stay","roam"]
                    if not a.no_radar and sense(m,other)["distance"]>1.8: options.append("approach")
                    now=time.monotonic()
                    if auto_speech and now-m.last_speech>15: options.append("speak")
                    if painter and auto_paint and now-m.last_paint>=a.paint_cooldown: options.extend(["paint","repaint"])
                    m.vote=vote(prompt+"\nMy thought: "+m.thought+"\nI choose one action ("+", ".join(options)+"):",options,push)
                    baseline=m.vote_mean.setdefault(tuple(options),{})
                    def logit(p):
                        p=min(1-1e-6,max(1e-6,p))
                        return math.log(p/(1-p))
                    m.lift={k:logit(p)-logit(baseline.get(k,p)) for k,p in m.vote.items()}
                    for k,p in m.vote.items(): baseline[k]=.95*baseline.get(k,p)+.05*p
                    winner=max(m.lift,key=m.lift.get)
                    choice=cmd.get("action") or (winner if m.lift[winner]>.35 else None)
                    if choice=="approach" and sense(m,other)["distance"]<=1.8: choice="stay"
                    if choice in ("stay","roam","approach"): m.intent=choice
                    if choice=="speak" and mode!="zero":
                        utterance,_=generate(context(m,other)+"\nSpeak one short sentence to "+other.name+". Report only what you know or ask a question. No stage directions.\nI say:",push,48)
                        utterance=utterance.split("\n")[0].split("What I say")[0].split("My next private thought:")[0].strip()[:400]
                        distance=sense(m,other)["distance"]; heard=distance<=8
                        if utterance and not any(line["text"].casefold()==utterance.casefold() for line in speech[-8:]):
                            if heard: other.inbox=(other.inbox+[m.name+": "+utterance])[-8:]
                            speech=(speech+[dict(speaker=m.name,text=utterance,heard=heard,distance=distance)])[-60:]
                        m.last_speech=now
                    if choice in ("paint","repaint") and painter and mode!="zero":
                        m.last_paint=now
                        x,z,y=m.pose; idx=None; placement=None
                        if choice=="paint" and len(room.objects)<len(photos)+a.max_canvases:
                            for dist in (2.,3.,4.,5.):
                                X,Z=x+dist*math.sin(y),z+dist*math.cos(y)
                                if all((X-P)**2+(Z-Q)**2>=1.7**2 for P,Q,_ in room.objects) and np.linalg.norm(np.array([X,Z])-other.pose[:2])>1.2:
                                    idx=len(room.objects); placement=(X,Z); break
                        elif choice=="repaint":
                            candidates=[]
                            pixels=view(m,other,ids=True)
                            for k,(X,Z,_) in enumerate(room.objects):
                                dx,dz=X-x,Z-z; u=math.cos(y)*dx-math.sin(y)*dz; depth=math.sin(y)*dx+math.cos(y)*dz
                                if depth>.25 and abs(u/depth)<.8 and (pixels==k).any(): candidates.append((abs(u/depth),k))
                            if candidates: idx=min(candidates)[1]
                        if idx is not None:
                            with lock: state["status"]=m.name+" is painting..."
                            try:
                                seed=a.seed+paint_count
                                picture=painter.paint(m.gist,mode=="shuffled",seed); paint_count+=1
                                picture.save(world/f"canvas_{idx}.png")
                                if placement: room.objects.append((*placement,picture))
                                else: room.objects[idx]=(*room.objects[idx][:2],picture)
                                (world/"positions.json").write_text(json.dumps([[X,Z] for X,Z,_ in room.objects]))
                                with (world/"paint.jsonl").open("a") as f: f.write(json.dumps(dict(agent=m.name,canvas=idx,action=choice,mode=mode,
                                    tick=tick,seed=seed,source="manual" if cmd.get("action") else "vote",
                                    vote=m.vote,lift=m.lift,thought=m.thought,gate=m.gate))+"\n")
                                with lock: state["status"]=m.name+" painted canvas "+str(idx)
                                if a.paint_pairs:
                                    try:
                                        folder=world/"pairs"; folder.mkdir(exist_ok=True)
                                        tag="shuffled" if mode=="shuffled" else "real"
                                        alt="real" if tag=="shuffled" else "shuffled"
                                        picture.save(folder/f"{paint_count}_{tag}.png")
                                        painter.paint(m.gist,alt=="shuffled",seed).save(folder/f"{paint_count}_{alt}.png")
                                    except Exception as err: print("Control failed:",err,flush=True)
                            except Exception as e:
                                with lock: state["status"]="Paint failed: "+str(e)
                        else:
                            with lock: state["status"]=m.name+": no available canvas"
                poses=[room.step_pose(m.pose,act) for act in A]
                with torch.no_grad():
                    next_views=eye.encode_batch([view(m,other,p) for p in poses])
                    m.fatigue=.9*m.fatigue+.1*unit(v-center)
                    # Motor evaluates predicted sensory consequences in workspace coordinates.
                    outcomes=unit((next_views-center)@M.T)
                    scores=outcomes@unit(m.gist)-.8*(unit(next_views-center)@m.fatigue)
                    if mode in ("blind","zero"): scores= -.8*(unit(next_views-center)@m.fatigue)
                    if m.intent=="approach":
                        # Explicit spatial motor skill, not a learned geometric bridge.
                        for k,p in enumerate(poses):
                            q=sense(m,other,p)
                            scores[k]=-(abs(q["distance"]-1.3)+abs(q["bearing"])/180)
                    elif m.intent=="stay":
                        for k in (1,2,5,6): scores[k]=-1e9
                    else:
                        for k in (1,5,6): scores[k]+=.06
                    for k in range(1,len(A)):
                        if not safe(m,other,poses[k]): scores[k]=-1e9
                    j=0 if mode=="zero" else int(scores.argmax())
                if mode!="zero" and m.intent=="roam":
                    valid=[k for k in (1,5,6,2,3,4) if float(scores[k])>-1e8]
                    if valid and max(float((next_views[k]-next_views[0]).norm()) for k in valid)<1e-3:
                        forward=[k for k in (1,5,6) if k in valid]
                        j=random.choice(forward or valid)
                m.expected=next_views[j].detach().clone()
                m.motor_scores=[round(float(x),3) for x in scores]
                m.pose=poses[j]; m.action=NAMES[j]
                m.trail=(m.trail+[m.pose.tolist()])[-600:]
                with lock:
                    state.update(agents=snapshot(),speech=speech,objects=[[X,Z] for X,Z,_ in room.objects],step=tick)
                with open("live_log.jsonl","a",encoding="utf8") as f:
                    f.write(json.dumps(dict(tick=tick,agent=m.name,before=before,radar=not a.no_radar,choice=choice,lift=m.lift,speech_candidate=utterance,pose=m.pose.tolist(),sense=sense(m,other),thought=m.thought,action=m.action,intent=m.intent,vote=m.vote,mode=mode,novelty=m.novelty,gate=m.gate,seeing=m.seeing,motor_scores=m.motor_scores))+"\n")
            tick+=1; time.sleep(.15)
    except KeyboardInterrupt: pass
    finally: server.shutdown(); server.server_close()

if __name__=="__main__": main()

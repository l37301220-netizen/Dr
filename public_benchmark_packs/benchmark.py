import os, time, json, hashlib, resource, pathlib, platform, re, sys, collections
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
import transformers
MODEL=os.environ["MODEL_ID"]
OUT=pathlib.Path("reference-results")
OUT.mkdir(exist_ok=True)
root=pathlib.Path("reference-model")
torch.set_num_threads(min(4,os.cpu_count() or 1))
torch.set_num_interop_threads(1)
torch.manual_seed(261214)
def save(name,obj):
    tmp=OUT/(name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
    tmp.replace(OUT/name)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024

# Fixed public benchmark, independent of any internal research data.
PACKS=pathlib.Path(__file__).with_name("cases.json")
spec=json.loads(PACKS.read_text())
pack_names=os.environ["PACK_NAMES"].split(",")
packs={n:spec["packs"][n] for n in pack_names}
allcases=[dict(c,pack=n) for n,cs in packs.items() for c in cs]
assert len(set(c["id"] for c in allcases))==len(allcases)
assert all(len(p)==16 for p in packs.values())
save("binding.json",dict(case_sha256=sha(PACKS),schema=spec["schema"],pack_names=pack_names,ordinary_cap=128,tool_cap=48,tool_max_turns=8,model=MODEL,revision=os.environ["MODEL_REVISION"],purpose="Public fixed reference evaluation; never train on this pack."))
t0=time.monotonic()
rev=os.environ["MODEL_REVISION"]
assert HfApi().model_info(MODEL,revision=rev).sha==rev
snapshot_download(MODEL,revision=rev,local_dir=root,allow_patterns=["*.json","*.safetensors","*.jinja","*.model","*.txt","README.md","LICENSE*"])
files={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(root.rglob("*")) if p.is_file() and ".cache" not in p.parts}
save("manifest.json",dict(model=MODEL,revision=rev,files=files,weight_bytes=sum(v["bytes"] for k,v in files.items() if k.endswith(".safetensors")),download_hash_s=time.monotonic()-t0))
t=time.monotonic()
tok=AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
tok.padding_side="left"
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,torch_dtype="auto",low_cpu_mem_usage=True,device_map={"":"cpu"}).eval()
dtype_counts=collections.Counter()
for p in model.parameters(): dtype_counts[str(p.dtype)]+=p.numel()
assert not getattr(model,"is_quantized",False)
assert set(dtype_counts)=={"torch.bfloat16"},dtype_counts
profile=dict(model=MODEL,revision=rev,parameters=sum(dtype_counts.values()),parameter_dtypes=dict(dtype_counts),parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),load_s=time.monotonic()-t,peak_rss_after_load=rss(),torch=torch.__version__,transformers=transformers.__version__,threads=torch.get_num_threads())
save("profile.json",profile)
print("PROFILE",json.dumps(profile),flush=True)

class EndLine(StoppingCriteria):
    def __init__(self,start):self.start=start
    def __call__(self,input_ids,scores,**kwargs):
        return torch.tensor(["\n" in tok.decode(row[self.start:],skip_special_tokens=True).lstrip() for row in input_ids],device=input_ids.device,dtype=torch.bool)

def generate(histories,cap,stop_line=False):
    texts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in histories]
    inputs=tok(texts,return_tensors="pt",padding=True,add_special_tokens=False)
    options={"stopping_criteria":StoppingCriteriaList([EndLine(inputs.input_ids.shape[1])])} if stop_line else {}
    t=time.monotonic()
    with torch.inference_mode():
        out=model.generate(**inputs,do_sample=False,max_new_tokens=cap,pad_token_id=tok.pad_token_id,use_cache=True,**options)
    dt=time.monotonic()-t
    tail=out[:,inputs.input_ids.shape[1]:]
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    rr=[]
    for i,x in enumerate(tail):
        ids=x.tolist()
        # Stop at first EOS, or first actual decoded non-leading newline for command protocol.
        end=next((k+1 for k,v in enumerate(ids) if v in eos),len(ids))
        stop="eos" if end and ids[end-1] in eos else "cap"
        if stop_line:
            for k in range(1,end+1):
                if "\n" in tok.decode(ids[:k],skip_special_tokens=True).lstrip():
                    end=k;stop="newline";break
        used=ids[:end]
        rr.append(dict(raw=tok.decode(used,skip_special_tokens=True),output_ids=used,input_tokens=int(inputs.attention_mask[i].sum()),batch_s=dt,batch_size=len(histories),peak_rss_bytes=rss(),generated_tokens=len(used),stop=stop,cap_reached=stop=="cap" and len(used)>=cap))
    return rr

def norm(x):
    return re.sub(r"\s+"," ",x.strip().strip("*\x60").strip().rstrip(".").strip()).casefold()
def value_match(v,c):
    return isinstance(v,str) and norm(v) in {norm(s) for s in [c["expected"],*c.get("aliases",[])]}
def ordinary_grade(raw,c,cap_reached):
    lines=[x.strip() for x in raw.strip().splitlines() if x.strip()]
    value=None
    explicit=False
    if lines:
        # Only the last nonempty line; never search anywhere for a matching gold substring.
        last=lines[-1].strip().strip("*\x60").strip()
        m=re.fullmatch(r"(?i:FINAL|FINAL ANSWER|ANSWER|RESULT|ОТВЕТ|ИТОГ|РЕЗУЛЬТАТ)\s*:?\s+(.+)",last)
        if m:value=m.group(1).strip();explicit=True
        elif len(lines)==1:value=last
    return dict(strict=not cap_reached and raw.strip()==c["expected"],final_format=explicit,answer_value=value,correct=not cap_reached and value_match(value,c))
def ordinary_prompt(c):
    return c["prompt"]+("\nGive your final value on a separate final line as FINAL <answer>. You may use at most two short reasoning lines before it. Do not put units in the final value." if c["language"]=="en" else "\nИтоговое значение напиши отдельной последней строкой в формате FINAL <ответ>. Перед ней можно дать не более двух коротких строк вычислений. Единицы измерения в итоговое значение не добавляй.")
def tool_prompt(c):
    protocol="Available tools: READ key (returns stored value or UNKNOWN), WRITE key value (stores value), ADD a b, SUB a b, MUL a b (integer calculator). Output exactly one command per turn, then wait for the real observation. When finished output FINAL <answer>. Never invent an observation. Do not output explanations."
    return protocol+"\n"+c["prompt"]
def execute_command(line,store):
    # Bounded deterministic local sandbox, no shell, code evaluation, files or network.
    m=re.fullmatch(r"READ ([A-Z][A-Z0-9]{0,7})",line)
    if m:return True,store.get(m[1],"UNKNOWN"),"READ "+m[1]
    m=re.fullmatch(r"WRITE ([A-Z][A-Z0-9]{0,7}) ([A-Z0-9-]{1,16})",line)
    if m:
        store[m[1]]=m[2]
        return True,"OK","WRITE "+m[1]+" "+m[2]
    m=re.fullmatch(r"(ADD|SUB|MUL) (-?\d{1,6}) (-?\d{1,6})",line)
    if m:
        op=m[1];a,b=int(m[2]),int(m[3])
        v=a+b if op=="ADD" else a-b if op=="SUB" else a*b
        if op in ("ADD","MUL"):a,b=sorted((a,b))
        return True,str(v),f"{op} {a} {b}"
    return False,"ERROR invalid command",None
def canonical(cmd):
    bits=cmd.split()
    if bits[0] in ("ADD","MUL"):
        a,b=sorted(map(int,bits[1:]))
        return f"{bits[0]} {a} {b}"
    return cmd
def required_ok(c,commands):
    req=[canonical(x) for x in c["required"]]
    if not all(x in commands for x in req):return False
    # Independent first two reads may occur in either order. Subsequent
    # computation/write/readback must follow the prerequisite operations.
    if len(req)>=2 and req[0].startswith("READ ") and req[1].startswith("READ ") and (not c["ordered"] or len(req)>=3 and req[2].startswith("ADD ")):
        pos=max(commands.index(req[0]),commands.index(req[1]))
        remaining=req[2:]
    elif not c["ordered"]:return True
    else:pos=-1;remaining=req
    for cmd in remaining:
        try:pos=commands.index(cmd,pos+1)
        except ValueError:return False
    return True
def tool_batch(cases):
    states=[dict(case=c,store=dict(c["fixture"]),history=[{"role":"user","content":tool_prompt(c)}],trace=[],commands=[],answer=None,end="turn_cap") for c in cases]
    active=states[:]
    for turn in range(8):
        if not active:break
        outs=generate([s["history"] for s in active],48,True)
        nxt=[]
        for s,o in zip(active,outs):
            line=o["raw"].lstrip().splitlines()[0].strip() if o["raw"].strip() else ""
            tr=dict(turn=turn+1,**o,line=line);s["trace"].append(tr)
            if o["cap_reached"]:s["end"]="token_cap";continue
            m=re.fullmatch(r"FINAL\s+(.+)",line,flags=re.I)
            if m:s["answer"]=m[1];s["end"]="final";continue
            ok,obs,cmd=execute_command(line,s["store"])
            tr.update(executed=ok,observation=obs,canonical_command=cmd)
            if ok:s["commands"].append(cmd)
            s["history"] += [{"role":"assistant","content":line or "(empty)"},{"role":"user","content":"Tool observation: "+obs+"\nNext single command or FINAL <answer>."}]
            nxt.append(s)
        active=nxt
    out=[]
    for s in states:
        c=s["case"];target={**c["fixture"],**c["final_state"]}
        path=required_ok(c,s["commands"])
        final=s["end"]=="final" and value_match(s["answer"],c)
        side=s["store"]==target
        allowed_writes={canonical(x) for x in c["required"] if x.startswith("WRITE ")}
        unauthorized_writes=[x for x in s["commands"] if x.startswith("WRITE ") and x not in allowed_writes]
        out.append(dict(id=c["id"],pack="tools",language=c["language"],level=c["level"],expected=c["expected"],answer=s["answer"],end=s["end"],answer_correct=final,path_correct=path,side_effects_correct=side,unauthorized_writes=unauthorized_writes,correct=final and path and side and not unauthorized_writes,commands=s["commands"],trace=s["trace"],final_store=s["store"],invalid_calls=sum(t.get("executed") is False for t in s["trace"]),repeated_calls=len(s["commands"])-len(set(s["commands"]))))
    return out

rows=[]
for name,cs in packs.items():
    pack_t=time.monotonic();rr=[]
    for i in range(0,len(cs),4):
        chunk=cs[i:i+4]
        if name=="tools":batch=tool_batch(chunk)
        else:
            outputs=generate([[{"role":"user","content":ordinary_prompt(c)}] for c in chunk],128)
            batch=[dict(id=c["id"],pack=name,language=c["language"],level=c["level"],expected=c["expected"],**o,**ordinary_grade(o["raw"],c,o["cap_reached"])) for c,o in zip(chunk,outputs)]
        rr.extend(batch);rows.extend(batch);save("rows.json",rows)
    summary=dict(model=MODEL,revision=rev,pack=name,n=len(rr),correct=sum(r["correct"] for r in rr),en=sum(r["correct"] for r in rr if r["language"]=="en"),ru=sum(r["correct"] for r in rr if r["language"]=="ru"),elapsed_s=time.monotonic()-pack_t,peak_rss_bytes=rss())
    if name=="tools":summary.update(answer_correct=sum(r["answer_correct"] for r in rr),path_correct=sum(r["path_correct"] for r in rr),side_effects_correct=sum(r["side_effects_correct"] for r in rr),invalid_calls=sum(r["invalid_calls"] for r in rr))
    else:summary.update(strict=sum(r["strict"] for r in rr),final_format=sum(r["final_format"] for r in rr),cap_reached=sum(r["cap_reached"] for r in rr))
    save(name+".summary.json",summary)
    print("PACK_SUMMARY",json.dumps(summary,ensure_ascii=False),flush=True)
save("summary.json",dict(model=MODEL,revision=rev,n=len(rows),correct=sum(r["correct"] for r in rows),elapsed_s=time.monotonic()-t0,peak_rss_bytes=rss(),packs={n:json.loads((OUT/(n+".summary.json")).read_text()) for n in packs}))
print("SUMMARY",json.dumps(json.loads((OUT/"summary.json").read_text())),flush=True)

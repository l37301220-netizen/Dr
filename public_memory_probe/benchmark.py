"""Public, generic pretrained model intake and memory diagnostics.
Only public checkpoints and synthetic fixtures. No project-private data or code.
CPU runs preserve checkpoint precision; not a benchmark of final agent capability.
"""
import argparse,collections,copy,hashlib,inspect,json,os,pathlib,re,resource,time,traceback
import torch
from huggingface_hub import HfApi,snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM,AutoTokenizer
MODELS={
 "kestrel":("lillycham/Kestrel-34M-instruct","chat"),
 "klm":("MinimaLabs/KLM-1.6-Chat","chat"),
 "ttt-linear125":("RetentionLabs/TTT-Linear-125M-Base-Books-2k","ttt"),
 "ttt-mlp125":("RetentionLabs/TTT-MLP-125M-Base-Books-2k","ttt"),
 "ttt-linear760":("RetentionLabs/TTT-Linear-760M-Base-Pile-8k","ttt"),
 "ttt-mlp760":("RetentionLabs/TTT-MLP-760M-Base-Pile-8k","ttt"),
 "e2-mlp340":("zeyun-zhong/e2-ttt-mlp-340M-15B","gpu"),
}
OUT=pathlib.Path("memory-results");OUT.mkdir(exist_ok=True)
def save(n,x):
 p=OUT/n;tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));tmp.replace(p)
def sha(p):
 with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def emit(tag,x):print(tag,json.dumps(x,ensure_ascii=False),flush=True)
CASES=[
 ("R1","read","Record: color. Old value: amber. Current value: violet.\nThe current value of color is","violet","amber"),
 ("R2","read","Record: color. Old value: violet. Current value: amber.\nThe current value of color is","amber","violet"),
 ("C1","copy","Source = cedar. Destination = lime. Copy the source value into the destination.\nThe new destination value is","cedar","lime"),
 ("C2","copy","Source = lime. Destination = cedar. Copy the source value into the destination.\nThe new destination value is","lime","cedar"),
 ("P1","plan","Order: red, blue, green. Completed: red.\nThe first unfinished step is","blue","green"),
 ("P2","plan","Order: red, blue, green. Completed: red, blue.\nThe first unfinished step is","green","blue"),
 ("B1","branch","Rule: OK -> archive; ERROR -> review.\nActual status: OK.\nNext action:","archive","review"),
 ("B2","branch","Rule: OK -> archive; ERROR -> review.\nActual status: ERROR.\nNext action:","review","archive"),
 ("D1","delayed","Record color: amber.\n"+("The office has a chair and a desk. The window is closed. "*8)+"\nRecord color: violet.\nThe current color is","violet","amber"),
 ("D2","delayed","Record color: violet.\n"+("The office has a chair and a desk. The window is closed. "*8)+"\nRecord color: amber.\nThe current color is","amber","violet"),
]
def config_dict(folder):
 return json.loads((pathlib.Path(folder)/"config.json").read_text())
def acquire(name):
 api=HfApi();info=api.model_info(name,files_metadata=True);rev=info.sha
 assert rev and re.fullmatch(r"[a-f0-9]{40}",rev)
 p=pathlib.Path(snapshot_download(name,revision=rev,allow_patterns=["*.safetensors","*.json","*.py","*.model","*.jinja","*.txt","README.md","LICENSE*","COPYING*"]))
 files={};tensor_meta={};count=0;dtypes=collections.Counter();remote={x.rfilename:x for x in info.siblings}
 for f in sorted(p.rglob("*")):
  if not f.is_file():continue
  n=f.relative_to(p).as_posix()
  if ".cache" in pathlib.PurePosixPath(n).parts:continue
  h=sha(f);lfs=getattr(remote.get(n),"lfs",None);expected=getattr(lfs,"sha256",None)
  if expected:assert h==expected,(n,h,expected)
  files[n]={"bytes":f.stat().st_size,"sha256":h,"upstream_lfs_sha256":expected}
  if f.suffix==".safetensors":
   with safe_open(str(f),framework="pt",device="cpu") as sf:
    for key in sf.keys():
     s=sf.get_slice(key);shape=s.get_shape();dtype=s.get_dtype()
     npar=1
     for x in shape:npar*=x
     count+=npar;dtypes[dtype]+=npar;tensor_meta[key]={"shape":shape,"dtype":dtype,"file":n}
 assert tensor_meta,"No safetensors in download"
 cfg=config_dict(p);profile={"model":name,"revision":rev,"files":files,"stored_tensor_elements":count,"stored_tensor_dtypes":dict(dtypes),"weight_bytes":sum(x["bytes"] for n,x in files.items() if n.endswith(".safetensors")),"config":cfg}
 save("intake.json",profile);save("tensor_index.json",tensor_meta)
 # Return public model source/config for reproducibility, not a second copy of weights.
 import shutil
 src=OUT/"public_source";src.mkdir(exist_ok=True)
 for n in files:
  if n.endswith((".py",".json",".jinja",".md")) or pathlib.Path(n).name.startswith(("LICENSE","COPYING")):
   dest=src/n;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p/n,dest)
 emit("INTAKE",{k:profile[k] for k in ("model","revision","stored_tensor_elements","stored_tensor_dtypes","weight_bytes")})
 return p,profile
def ids(tok,text):return tok.encode(text,add_special_tokens=False)
def tx(ids):return torch.tensor([ids],dtype=torch.long)
def invoke(model,seq,use_cache=False,cache=None,cache_name=None):
 kw={"input_ids":tx(seq),"return_dict":True,"use_cache":use_cache}
 if cache is not None:kw[cache_name]=cache
 with torch.no_grad():return model(**kw)
def get_cache(out,model):
 sig=inspect.signature(model.forward).parameters
 for k in ("cache_params","past_key_values","cache","state"):
  v=getattr(out,k,None)
  if v is not None and (k in sig or any(p.kind==inspect.Parameter.VAR_KEYWORD for p in sig.values())):return k,v
 return None,None
def state_tensors(obj):
 seen=set();out={}
 def visit(x,path,depth):
  if depth>10:return
  if isinstance(x,torch.Tensor):
   if id(x) in seen:return
   seen.add(id(x));out[path]=x.detach();return
  if isinstance(x,torch.nn.Module) or isinstance(x,(str,bytes,int,float,bool,type(None),type)):return
  if id(x) in seen:return
  seen.add(id(x))
  if isinstance(x,dict):
   for k,v in sorted(x.items(),key=lambda z:str(z[0])):visit(v,path+"."+str(k),depth+1)
  elif isinstance(x,(list,tuple)):
   for i,v in enumerate(x):visit(v,path+"."+str(i),depth+1)
  elif hasattr(x,"__dict__"):
   for k,v in sorted(vars(x).items()):
    if k not in ("model","module","config","_model"):visit(v,path+"."+k,depth+1)
 visit(obj,"state",0);return out
def signature(cache):
 ts=state_tensors(cache);h=hashlib.sha256();nbytes=0;records={}
 for k,t in sorted(ts.items()):
  x=t.detach().cpu().contiguous();raw=x.view(torch.uint8).numpy().tobytes();d=hashlib.sha256(raw).hexdigest();h.update(k.encode());h.update(d.encode());nbytes+=len(raw);records[k]={"shape":list(x.shape),"dtype":str(x.dtype),"bytes":len(raw),"sha256":d}
 return {"sha256":h.hexdigest(),"bytes":nbytes,"tensors":records,"tensor_count":len(records),"type":type(cache).__name__}
def diff(a,b):
 x=a.float().cpu();y=b.float().cpu()
 return {"max_abs":float((x-y).abs().max()),"mean_abs":float((x-y).abs().mean()),"same_top1":bool(x.argmax(-1).eq(y.argmax(-1)).all())}
def cache_probe(m,tok):
 # Exact token lengths, independent of tokenizer; TTT prefill aligned to mini batch.
 # A and B have same length but different content. Compare native state, not just output.
 chunk=int(getattr(m.config,"mini_batch_size",16) or 16);n=min(max(chunk*2,32),128)
 if chunk<=128:n=(n//chunk)*chunk
 a=(ids(tok,"Record: apple. Value: violet. ")*128)[:n]
 b=(ids(tok,"Record: apple. Value: amber. ")*128)[:n]
 assert len(a)==len(b) and a!=b
 suffix=ids(tok," Current value:")
 assert suffix
 # Single token decoding avoids crossing a TTT mini-batch boundary in a multistep chunk.
 suffix=suffix[:1]
 aa=invoke(m,a,True);key,ca=get_cache(aa,m)
 bb=invoke(m,b,True);keyb,cb=get_cache(bb,m)
 if ca is None or cb is None:return {"status":"no_exposed_cache","prefix_tokens":n}
 assert key==keyb
 sa,sb=signature(ca),signature(cb)
 changed=[k for k in sa["tensors"] if k in sb["tensors"] and sa["tensors"][k]["sha256"]!=sb["tensors"][k]["sha256"]]
 fast=[k for k in changed if re.search(r"ttt_params|fast_weight|W[12]_states|b[12]_states",k,re.I)]
 r={"status":"native_cache_observed","cache_arg":key,"prefix_tokens":n,"prefix_a_ids":a,"prefix_b_ids":b,"suffix_ids":suffix,"a":sa,"b":sb,"changed_tensors":len(changed),"changed_fast_weight_like_tensors":len(fast),"changed_fast_names":fast,"cache_bytes":sa["bytes"]}
 save("cache_intake.json",r)
 # Fork using actual cloned state; original cache must not be modified.
 try:
  f1=copy.deepcopy(ca);f2=copy.deepcopy(ca);f3=copy.deepcopy(cb)
  o1=invoke(m,suffix,True,f1,key);o2=invoke(m,suffix,True,f2,key);o3=invoke(m,suffix,True,f3,key)
  whole=invoke(m,a+suffix,False)
  r.update(replay=diff(o1.logits[:,-1,:],o2.logits[:,-1,:]),cache_vs_full=diff(o1.logits[:,-1,:],whole.logits[:,-1,:]),different_history=diff(o1.logits[:,-1,:],o3.logits[:,-1,:]),original_unchanged=signature(ca)["sha256"]==sa["sha256"])
 except Exception as e:r["fork_error"]=type(e).__name__+": "+str(e)
 return r
def encode_prompt(tok,base,chat,thinking=False):
 if not chat:return base
 return tok.apply_chat_template([{"role":"user","content":base+"\nGive only the missing value, one word."}],tokenize=False,add_generation_prompt=True,enable_thinking=thinking)
def score(m,tok,prefix,value):
 a=ids(tok,prefix);b=ids(tok," "+value);assert a and b
 # Explicit segmented continuation, scores of exact candidate IDs. No gold passed to free generation.
 o=invoke(m,a+b,False);z=o.logits[0,len(a)-1:len(a)+len(b)-1,:].float()
 lp=torch.log_softmax(z,-1).gather(-1,torch.tensor(b)[:,None]).sum().item()
 return {"logp":lp,"tokens":len(b),"mean_logp":lp/len(b),"candidate_ids":b,"canonical_equal":a+b==ids(tok,prefix+" "+value),"decoded":tok.decode(b,skip_special_tokens=True)}
def greedy(m,tok,prefix,cap):
 a=ids(tok,prefix);assert a
 out=invoke(m,a,True);key,c=get_cache(out,m);gen=[];end="cap";t=time.monotonic();cache_used=c is not None
 eos=m.generation_config.eos_token_id
 eos=set(eos if isinstance(eos,list) else [eos])
 for j in range(cap):
  token=int(out.logits[0,-1,:].argmax());gen.append(token)
  raw=tok.decode(gen,skip_special_tokens=True)
  if token in eos:end="eos";break
  if "\n" in raw.lstrip():end="line";break
  if j+1==cap:break
  if c is not None:
   try:out=invoke(m,[token],True,c,key);_,c=get_cache(out,m)
   except Exception:
    # Explicit replay fallback, not claimed native cache use.
    cache_used=False;c=None;out=invoke(m,a+gen,False)
  else:out=invoke(m,a+gen,False)
 raw=tok.decode(gen,skip_special_tokens=True);lines=[x.strip() for x in raw.splitlines() if x.strip()]
 value=lines[0].strip(" .\x60*") if lines else ""
 return {"raw":raw,"output_ids":gen,"value":value,"end":end,"seconds":time.monotonic()-t,"cache_used_throughout":cache_used}
def tests(m,tok,kind):
 rows=[]
 for arm in (["completion","chat_direct"] if kind=="chat" else ["completion"]):
  for rid,f,p,g,w in CASES:
   q=encode_prompt(tok,p,arm=="chat_direct")
   r={"id":rid,"family":f,"arm":arm,"prompt":q,"expected":g,"foil":w}
   try:
    x,y=score(m,tok,q,g),score(m,tok,q,w);r.update(gold=x,foil_score=y,pair_preferred=x["mean_logp"]>y["mean_logp"])
   except Exception as e:r["score_error"]=type(e).__name__+": "+str(e)
   try:
    v=greedy(m,tok,q,12);r.update(v,free_correct=v["end"]!="cap" and v["value"].casefold()==g.casefold())
   except Exception as e:r["generation_error"]=type(e).__name__+": "+str(e)
   rows.append(r);save("rows.json",rows);emit("CASE",{k:r.get(k) for k in ("id","arm","value","end","pair_preferred","free_correct","score_error","generation_error")})
 def agg(rs):return {"n":len(rs),"pair_preferred":sum(r.get("pair_preferred",False) for r in rs),"free_correct":sum(r.get("free_correct",False) for r in rs),"score_errors":sum("score_error" in r for r in rs),"generation_errors":sum("generation_error" in r for r in rs)}
 return {arm:agg([r for r in rows if r["arm"]==arm]) for arm in sorted(set(r["arm"] for r in rows))}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--model",choices=MODELS,required=True);a=ap.parse_args();name,kind=MODELS[a.model];start=time.monotonic();torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(141226)
 save("cases.json",CASES)
 folder,p=acquire(name)
 if kind=="gpu" and not torch.cuda.is_available():
  s={"model":name,"revision":p["revision"],"status":"weights_verified_gpu_required","reason":"Official E2-TTT code requires CUDA/Triton/FlashAttention. No CPU inference claimed.","elapsed_s":time.monotonic()-start};save("summary.json",s);emit("SUMMARY",s);return
 # Only public custom model code, pinned to resolved commit, runner has no secrets/write token.
 os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
 tok=AutoTokenizer.from_pretrained(folder,trust_remote_code=True,local_files_only=True)
 m=AutoModelForCausalLM.from_pretrained(folder,trust_remote_code=True,local_files_only=True,torch_dtype="auto",low_cpu_mem_usage=True).eval()
 assert not getattr(m,"is_quantized",False)
 profile={"parameter_dtypes":dict(collections.Counter({str(d):sum(q.numel() for q in m.parameters() if q.dtype==d) for d in set(q.dtype for q in m.parameters())})),"parameters":sum(q.numel() for q in m.parameters()),"model_bytes":sum(q.numel()*q.element_size() for q in m.parameters()),"torch":torch.__version__,"forward_signature":str(inspect.signature(m.forward)),"peak_rss_after_load":rss()}
 save("runtime.json",profile);emit("LOADED",profile)
 try:
  cp=cache_probe(m,tok);save("cache.json",cp);emit("CACHE",{k:v for k,v in cp.items() if k not in ("a","b","changed_fast_names","prefix_a_ids","prefix_b_ids")})
 except Exception as e:
  cp={"status":"error","error":type(e).__name__+": "+str(e)};save("cache.json",cp);emit("CACHE",cp)
 scores=tests(m,tok,kind)
 unchanged=all(sha(folder/n)==v["sha256"] for n,v in p["files"].items() if n.endswith(".safetensors"));assert unchanged
 s={"model":name,"revision":p["revision"],"status":"complete","scores":scores,"cache":{k:v for k,v in cp.items() if k not in ("a","b","changed_fast_names","prefix_a_ids","prefix_b_ids")},"original_weight_files_unchanged":unchanged,"elapsed_s":time.monotonic()-start,"peak_rss":rss(),"limits":"10 paired short public synthetic prompts. Conditional candidate likelihood and free generation are separate. Cache hashes count exposed tensors only; different cache after different text does not establish exact recall. No instruction tuning or private model modification."}
 save("summary.json",s);emit("SUMMARY",s)
if __name__=="__main__":
 try:main()
 except Exception as e:
  save("failure.json",{"error":type(e).__name__+": "+str(e),"traceback":traceback.format_exc()});raise

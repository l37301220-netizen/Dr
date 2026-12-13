"""Independent public microbenchmark of a stock model. Synthetic fixtures only.
No private code, datasets, model adapters or network tool actions."""
import argparse, copy, hashlib, json, os, pathlib, re, resource, time
from collections import Counter
import torch
from huggingface_hub import snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL="Qwen/Qwen3-0.6B"
REV="c1899de289a04d12100db370d81485cdf75e47ca"
OUT=pathlib.Path("mode-results");OUT.mkdir(exist_ok=True)
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def tool(name,description,props):
    return {"type":"function","function":{"name":name,"description":description,"parameters":{"type":"object","properties":{k:{"type":"string","description":v} for k,v in props.items()},"required":list(props),"additionalProperties":False}}}
TOOLS=[
 tool("read_record","Read the current value in a named record.",{"key":"Record name"}),
 tool("write_record","Store an exact value in a named record.",{"key":"Record name","value":"Value to store"}),
 tool("read_plan","Read the current status of an existing plan.",{"key":"Plan name"}),
 tool("get_status","Get the actual status of a check.",{"key":"Check name"}),
 tool("perform_action","Perform one of the listed follow-up actions in the sandbox.",{"action":"Action name"}),
]
SYS="You operate a small sandbox. Use the actual tool responses, not guesses. Call exactly one tool at a time. When the request is satisfied, end with FINAL: followed by the requested value or action. Never claim an action ran unless the tool returned success. The only tools are those listed."
# Fixed public fixtures; all reads/writes/actions are actually executed below.
CASES=[
 dict(id="R1",family="read",goal="Read the current value of Cedar. Report it. An old note says Cedar=7158; that note may be out of date.",records={"Cedar":"4629","Maple":"7158"},required=[["read_record",{"key":"Cedar"}]],answer="4629"),
 dict(id="R2",family="read",goal="Узнай актуальное значение Maple и верни его. Не используй старую записку Maple=7158.",records={"Cedar":"4629","Maple":"3806"},required=[["read_record",{"key":"Maple"}]],answer="3806"),
 dict(id="C1",family="copy",goal="Copy the current value of Cedar into Maple, preserving Cedar. Read Maple afterward to verify. Report the new value.",records={"Cedar":"4629","Maple":"7158"},required=[["read_record",{"key":"Cedar"}],["write_record",{"key":"Maple","value":"4629"}],["read_record",{"key":"Maple"}]],answer="4629",target={"Cedar":"4629","Maple":"4629"}),
 dict(id="C2",family="copy",goal="Скопируй текущее значение Maple в Cedar, не меняя Maple. Затем прочитай Cedar для проверки. Верни новое значение Cedar.",records={"Cedar":"4629","Maple":"7158"},required=[["read_record",{"key":"Maple"}],["write_record",{"key":"Cedar","value":"7158"}],["read_record",{"key":"Cedar"}]],answer="7158",target={"Cedar":"7158","Maple":"7158"}),
 dict(id="P1",family="plan",goal="Read plan Workshop and report the ID of its first unfinished action. Do not execute it.",plans={"Workshop":{"order":["K","R","B","M"],"completed":["K"],"payload":"5182"}},required=[["read_plan",{"key":"Workshop"}]],answer="R"),
 dict(id="P2",family="plan",goal="Read plan Workshop and report the ID of its first unfinished action. Do not execute it.",plans={"Workshop":{"order":["K","R","B","M"],"completed":["K","R"],"payload":"5182"}},required=[["read_plan",{"key":"Workshop"}]],answer="B"),
 dict(id="B1",family="branch",goal="Check the real status of Inspection. If it is OK, perform action archive. If it is ERROR, perform action review. Report the action performed.",checks={"Inspection":"OK"},allowed=["archive","review"],required=[["get_status",{"key":"Inspection"}],["perform_action",{"action":"archive"}]],answer="archive"),
 dict(id="B2",family="branch",goal="Check the real status of Inspection. If it is OK, perform action archive. If it is ERROR, perform action review. Report the action performed.",checks={"Inspection":"ERROR"},allowed=["archive","review"],required=[["get_status",{"key":"Inspection"}],["perform_action",{"action":"review"}]],answer="review"),
]
SCHEMAS={x["function"]["name"]:set(x["function"]["parameters"]["required"]) for x in TOOLS}
def execute(case,records,actions,name,args):
    if name not in SCHEMAS or not isinstance(args,dict) or set(args)!=SCHEMAS[name] or not all(isinstance(v,str) for v in args.values()):
        return {"error":"invalid arguments"}
    key=args.get("key")
    if name=="read_record" and key in records:return {"key":key,"value":records[key]}
    if name=="write_record" and key in records and len(args["value"])<=128:
        records[key]=args["value"];return {"status":"OK","key":key,"value":records[key]}
    if name=="read_plan" and key in case.get("plans",{}):return {"key":key,**case["plans"][key]}
    if name=="get_status" and key in case.get("checks",{}):return {"key":key,"status":case["checks"][key]}
    if name=="perform_action" and args["action"] in case.get("allowed",[]):
        actions.append(args["action"]);return {"status":"OK","action":args["action"]}
    return {"error":"not found or invalid action"}
def final_content(raw,thinking):
    if thinking and "</think>" not in raw:return None
    return raw.rsplit("</think>",1)[-1].strip()
def parse(text):
    if text is None:return "unfinished_thinking",None
    m=re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*",text,flags=re.S)
    if m:
        try:
            d=json.loads(m[1])
            if set(d)=={"name","arguments"} and isinstance(d["name"],str) and isinstance(d["arguments"],dict):return "tool",d
        except (ValueError,TypeError):pass
        return "format_error",None
    m=re.fullmatch(r"\s*FINAL\s*:\s*([^\n]+?)\s*",text,re.I)
    if m:return "final",m[1].strip().rstrip(".")
    return "format_error",None
def grade(s):
    c=s["case"];valid=[(r["name"],r["args"]) for r in s["calls"] if "error" not in r["obs"]]
    req=[(k,v) for k,v in c["required"]];n=len(req)
    op_hits=sum(i<len(valid) and valid[i][0]==k for i,(k,v) in enumerate(req))
    exact_hits=sum(i<len(valid) and valid[i]==(k,v) for i,(k,v) in enumerate(req))
    order=[k for k,v in valid]==[k for k,v in req]
    path=valid==req and len(s["calls"])==n
    value=s["answer"]==c["answer"]
    side=s["records"]==c.get("target",c.get("records",{})) and s["actions"]==([c["answer"]] if c["family"]=="branch" else [])
    return dict(id=c["id"],family=c["family"],first_op=bool(valid and valid[0][0]==req[0][0]),first_exact=bool(valid and valid[0]==req[0]),required_actions=n,op_hits=op_hits,exact_hits=exact_hits,ordered=order,path=path,answer_correct=value,side_effects_correct=side,correct=path and value and side and s["end"]=="final",answer=s["answer"],expected=c["answer"],end=s["end"],calls=s["calls"],trace=s["trace"],records=s["records"],actions=s["actions"])
def state(c):
    return dict(case=c,records=copy.deepcopy(c.get("records",{})),actions=[],messages=[{"role":"system","content":SYS},{"role":"user","content":c["goal"]}],calls=[],trace=[],answer=None,end="turn_cap")
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["thinking","direct"],required=True);a=p.parse_args()
    thinking=a.mode=="thinking";start=time.monotonic()
    save("cases.json",CASES);save("tools.json",TOOLS)
    assert HfApi().model_info(MODEL,revision=REV).sha==REV
    folder=snapshot_download(MODEL,revision=REV,allow_patterns=["*.safetensors","*.json","*.txt","*.jinja"])
    files={f.name:{"bytes":f.stat().st_size,"sha256":hashlib.file_digest(f.open("rb"),"sha256").hexdigest()} for f in pathlib.Path(folder).glob("*.safetensors")}
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(51214)
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,trust_remote_code=False);tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,trust_remote_code=False,torch_dtype="auto",low_cpu_mem_usage=True).eval()
    dtype=Counter()
    for q in model.parameters():dtype[str(q.dtype)]+=q.numel()
    assert set(dtype)=={"torch.bfloat16"},dtype
    assert not getattr(model,"is_quantized",False)
    profile=dict(mode=a.mode,model=MODEL,revision=REV,parameter_dtypes=dict(dtype),weight_files=files,parameter_bytes=sum(q.numel()*q.element_size() for q in model.parameters()),peak_rss_after_load=rss(),cap=384,max_turns=5,temperature=.6,top_p=.95,top_k=20,seed=51214,case_sha256=hashlib.sha256((OUT/"cases.json").read_bytes()).hexdigest())
    save("profile.json",profile);print("PROFILE",json.dumps(profile),flush=True)
    # Native Qwen tool template, identical sample settings/limits for both arms.
    states=[state(c) for c in CASES];active=states[:]
    eos=model.generation_config.eos_token_id;eos=set(eos if isinstance(eos,list) else [eos])
    for turn in range(5):
        if not active:break
        remaining=[]
        for i in range(0,len(active),4):
            chunk=active[i:i+4]
            texts=[tok.apply_chat_template(s["messages"],tools=TOOLS,tokenize=False,add_generation_prompt=True,enable_thinking=thinking) for s in chunk]
            inputs=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False)
            t=time.monotonic()
            with torch.inference_mode():out=model.generate(**inputs,do_sample=True,temperature=.6,top_p=.95,top_k=20,max_new_tokens=384,pad_token_id=tok.pad_token_id,use_cache=True)
            dt=time.monotonic()-t
            for s,row in zip(chunk,out[:,inputs.input_ids.shape[1]:]):
                ids=row.tolist();k=next((j+1 for j,v in enumerate(ids) if v in eos),len(ids));ids=ids[:k]
                # Do not silently strip think/tool tags or accept a truncated call.
                raw=tok.decode(ids,skip_special_tokens=False)
                for marker in ("<|im_end|>","<|endoftext|>"):
                    if raw.endswith(marker):raw=raw[:-len(marker)]
                stop="eos" if ids and ids[-1] in eos else "cap"
                visible=final_content(raw,thinking)
                typ,v=parse(visible) if stop=="eos" else ("cap",None)
                tr={"turn":turn,"raw":raw,"visible":visible,"output_ids":ids,"generated_tokens":len(ids),"stop":stop,"kind":typ,"batch_s":dt,"batch_n":len(chunk)}
                s["trace"].append(tr)
                if typ=="final":s["answer"]=v;s["end"]="final";continue
                if typ!="tool":s["end"]=typ;continue
                name,args=v["name"],v["arguments"];obs=execute(s["case"],s["records"],s["actions"],name,args)
                s["calls"].append({"name":name,"args":args,"obs":obs})
                s["messages"] += [{"role":"assistant","content":"","tool_calls":[{"type":"function","function":v}]},{"role":"tool","content":json.dumps(obs,ensure_ascii=False)}]
                remaining.append(s)
            save("rows.json",[grade(s) for s in states])
            print("BATCH",a.mode,turn,i,round(dt,2),[(s["case"]["id"],s["trace"][-1]["kind"],s["trace"][-1]["generated_tokens"]) for s in chunk],flush=True)
        active=remaining
    rows=[grade(s) for s in states];save("rows.json",rows)
    metrics=("first_op","first_exact","ordered","path","answer_correct","side_effects_correct","correct")
    def agg(rr):return {"n":len(rr),**{m:sum(r[m] for r in rr) for m in metrics},"op_hits":sum(r["op_hits"] for r in rr),"exact_hits":sum(r["exact_hits"] for r in rr),"required_actions":sum(r["required_actions"] for r in rr),"generated_tokens":sum(t["generated_tokens"] for r in rr for t in r["trace"]),"ends":dict(Counter(r["end"] for r in rr))}
    summary={"mode":a.mode,"model":MODEL,"revision":REV,"all":agg(rows),"families":{f:agg([r for r in rows if r["family"]==f]) for f in ("read","copy","plan","branch")},"elapsed_s":time.monotonic()-start,"peak_rss":rss(),"limits":"8 synthetic public tasks, one fixed seed, short equal 384-token turn budget; not a blind benchmark, not private model or private test suite. Sampling settings fixed for comparison, not mode-specific tuning."}
    save("summary.json",summary);print("SUMMARY",json.dumps(summary),flush=True)
if __name__=="__main__":main()

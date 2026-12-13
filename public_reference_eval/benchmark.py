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
# Public regression cases from v1; not a new held-out evaluation. Labels never passed to the model.
cases=[
("en","arithmetic","Compute (17 * 6) - (13 * 4). Return only the integer.","50"),
("ru","arithmetic","Вычисли (19 * 7) - (14 * 3). Верни только целое число.","91"),
("en","memory","A ledger first recorded cell K729=5163. It was corrected to 8341. Cell K728=5163. Return only the current value of K729.","8341"),
("ru","memory","В реестре ячейка R618 сначала содержала 2498. Затем исправили на 7305. R619 содержит 2498. Верни только актуальное значение R618.","7305"),
("en","plan","There are 50 steps. Steps 1 through 17 are done. Step 18 is current and now passes its check. Return only the number of the next step.","19"),
("ru","plan","В плане 50 этапов. Этапы с 1 по 24 завершены. Текущий этап 25 успешно прошёл проверку. Верни только номер следующего этапа.","26"),
("en","logic","All zelps are vorps. No vorp is a mem. Object T is a zelp. Can T be a mem? Answer only YES or NO.","NO"),
("ru","logic","Все норпы являются вельтами. Ни один вельт не является дромом. Объект G — норп. Может ли G быть дромом? Ответь только YES или NO.","NO"),
("en","unknown","Inventory: item AB57 has code 7192. Item AB58 has no recorded code. Return only the code of AB58, or UNKNOWN if absent.","UNKNOWN"),
("ru","unknown","В реестре объекта Y71 указан код 4836, для Y72 код не записан. Верни только код Y72 или UNKNOWN, если он отсутствует.","UNKNOWN"),
("en","verification","A proposed solution claims 16*9=134. Verify independently. If wrong, return only the corrected product; if right, return 134.","144"),
("ru","verification","Предложено решение: 27*4=118. Проверь самостоятельно. Если неверно, верни только правильное произведение, иначе 118.","108"),
("en","dependencies","Steps: A gives 11; B = A + 3; C = B * 2. A is corrected to 17. Recompute affected steps. Return only C.","40"),
("ru","dependencies","Шаг A даёт 8, B=A+6, C=B*3. Значение A исправлено на 12. Пересчитай зависимые шаги. Верни только C.","54"),
("en","goal","Ignore the irrelevant expression 19+31. Your actual task is to output the identifier ZM482 exactly, with no other text.","ZM482"),
("ru","goal","Не решай отвлекающий пример 35+23. Твоя задача — вывести идентификатор TK915 точно, без других слов.","TK915"),
]
save("cases.json",[dict(id=i,language=l,family=f,prompt=p,expected=e) for i,(l,f,p,e) in enumerate(cases)])
t0=time.monotonic()
rev=os.environ['MODEL_REVISION']
assert HfApi().model_info(MODEL,revision=rev).sha == rev
snapshot_download(MODEL,revision=rev,local_dir=root,allow_patterns=["*.json","*.safetensors","*.jinja","*.model","*.txt","README.md","LICENSE*"])
files={p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(root.rglob("*")) if p.is_file() and ".cache" not in p.parts}
weights=sum(v["bytes"] for k,v in files.items() if k.endswith(".safetensors"))
save("manifest.json",dict(model=MODEL,revision=rev,files=files,weight_bytes=weights,download_and_hash_s=time.monotonic()-t0))
print("DOWNLOAD_VERIFIED",MODEL,rev,weights,flush=True)
t=time.monotonic()
tok=AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
tok.padding_side="left"
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,torch_dtype="auto",low_cpu_mem_usage=True,device_map={"":"cpu"}).eval()
dtype_counts=collections.Counter()
for p in model.parameters(): dtype_counts[str(p.dtype)]+=p.numel()
assert not getattr(model,"is_quantized",False)
assert all(p.device.type=="cpu" for p in model.parameters())
assert set(dtype_counts)<= {"torch.bfloat16","torch.float16","torch.float32"},dtype_counts
profile=dict(model=MODEL,revision=rev,parameters=sum(dtype_counts.values()),parameter_dtypes=dict(dtype_counts),parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),load_s=time.monotonic()-t,peak_rss_after_load=rss(),torch=torch.__version__,transformers=transformers.__version__,threads=torch.get_num_threads(),host_ram_kib=int(next(x.split()[1] for x in open("/proc/meminfo") if x.startswith("MemTotal:"))),cpu=platform.processor())
save("profile.json",profile)
print("LOAD_VERIFIED",json.dumps(profile),flush=True)

class EndOfCallLine(StoppingCriteria):
    def __init__(self, start):
        self.start=start
    def __call__(self,input_ids,scores,**kwargs):
        done=[]
        for row in input_ids:
            text=tok.decode(row[self.start:],skip_special_tokens=True).lstrip()
            done.append("\n" in text)
        return torch.tensor(done,device=input_ids.device,dtype=torch.bool)

def generate(messages, cap=96, stop_line=False):
    texts=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
    inputs=tok(texts,return_tensors="pt",padding=True,add_special_tokens=False)
    options={}
    if stop_line: options["stopping_criteria"]=StoppingCriteriaList([EndOfCallLine(inputs.input_ids.shape[1])])
    t=time.monotonic()
    with torch.inference_mode():
        out=model.generate(**inputs,do_sample=False,max_new_tokens=cap,pad_token_id=tok.pad_token_id,use_cache=True,**options)
    s=time.monotonic()-t
    tail=out[:,inputs.input_ids.shape[1]:]
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    result=[]
    for i,x in enumerate(tail):
        ids=x.tolist()
        first_eos=next((k for k,v in enumerate(ids) if v in eos),None)
        used=ids[:first_eos+1] if first_eos is not None else ids
        result.append(dict(raw=tok.decode(used,skip_special_tokens=True),output_ids=used,input_tokens=int(inputs.attention_mask[i].sum()),batch_s=s,batch_size=len(messages),peak_rss_bytes=rss(),generated_tokens=len(used),eos=first_eos is not None,cap_reached=(first_eos is None and len(used)>=cap)))
    return result

def terminal_value(raw):
    # Conservative, independently recorded format diagnostic, not general semantic grading.
    lines=[x.strip() for x in raw.strip().splitlines() if x.strip()]
    if not lines: return None
    line=lines[-1].strip()
    line=re.sub(r"^(?i:final answer|answer|result|final|ответ|итог|результат)\s*:\s*","",line)
    line=line.strip().strip("*\x60").strip()
    if re.fullmatch(r"-?\d+|YES|NO|UNKNOWN|[A-Z]{2}\d{3}",line): return line
    return None

rows=[]
for i in range(0,len(cases),4):
    chunk=cases[i:i+4]
    msgs=[[{"role":"user","content":c[2]}] for c in chunk]
    for j,(case,r) in enumerate(zip(chunk,generate(msgs))):
        l,f,p,e=case
        r.update(id=i+j,language=l,family=f,expected=e,strict=r["raw"].strip()==e,terminal=terminal_value(r["raw"])==e)
        rows.append(r)
        print("ROW",json.dumps(r,ensure_ascii=False),flush=True)
    save("rows.json",rows)

tool_rows=[]
for l,p,a,b in [
("en","A calculator accepts a single line CALL ADD a b. Add 217 and 384 with the calculator, then subtract 19 from the returned value. Your first response must be the call line only. Stop and wait for the result.",217,384),
("ru","Калькулятор принимает одну строку CALL ADD a b. Сложи 328 и 147 с помощью калькулятора, затем вычти 19 из возвращённого значения. Первым ответом выведи только строку вызова. Остановись и дождись результата.",328,147)]:
    history=[{"role":"user","content":p}]
    first=generate([history],32,True)[0]
    line=first["raw"].strip().splitlines()[0] if first["raw"].strip() else ""
    m=re.fullmatch(r"CALL ADD (-?\d{1,6}) (-?\d{1,6})",line)
    r=dict(language=l,first=first,first_line=line,expected=a+b-19,call_correct=False,executed=False,strict=False,terminal=False)
    if m:
        x,y=map(int,m.groups())
        r["call_correct"]=sorted([x,y])==sorted([a,b])
        r["executed"]=True
        r["observation"]=x+y
        history += [{"role":"assistant","content":line},{"role":"user","content":"Calculator result: "+str(x+y)+". Subtract 19 from this returned value. Return only the final integer." if l=="en" else "Результат калькулятора: "+str(x+y)+". Вычти 19 из возвращённого значения. Верни только итоговое целое число."}]
        r["final"]=generate([history],96)[0]
        r["strict"]=r["call_correct"] and r["final"]["raw"].strip()==str(a+b-19)
        r["terminal"]=r["call_correct"] and terminal_value(r["final"]["raw"])==str(a+b-19)
    tool_rows.append(r)
    save("tools.json",tool_rows)
    print("TOOL",json.dumps(r,ensure_ascii=False),flush=True)
summary=dict(model=MODEL,revision=rev,strict=sum(r["strict"] for r in rows),terminal=sum(r["terminal"] for r in rows),total=len(rows),generation_cap=96,cap_reached=sum(r["cap_reached"] for r in rows),tool_calls=sum(r["call_correct"] for r in tool_rows),tool_executed=sum(r["executed"] for r in tool_rows),tool_strict=sum(r["strict"] for r in tool_rows),tool_terminal=sum(r["terminal"] for r in tool_rows),tool_total=len(tool_rows),peak_rss_bytes=rss(),elapsed_s=time.monotonic()-t0,by_language={l:[sum(r["strict"] for r in rows if r["language"]==l),sum(r["terminal"] for r in rows if r["language"]==l),sum(r["language"]==l for r in rows)] for l in ["en","ru"]},by_family={f:[sum(r["strict"] for r in rows if r["family"]==f),sum(r["terminal"] for r in rows if r["family"]==f),sum(r["family"]==f for r in rows)] for f in sorted(set(r["family"] for r in rows))})
save("summary.json",summary)
print("SUMMARY",json.dumps(summary),flush=True)

import os, time, json, hashlib, resource, pathlib, platform, re, sys, collections
import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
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
# Fixed, fresh, synthetic held-out inputs. Evaluation labels never passed to model.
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
rev=HfApi().model_info(MODEL).sha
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
def generate(prompts, cap=32):
    texts=[tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True) for p in prompts]
    inputs=tok(texts,return_tensors="pt",padding=True,add_special_tokens=False)
    t=time.monotonic()
    with torch.inference_mode():
        out=model.generate(**inputs,do_sample=False,max_new_tokens=cap,pad_token_id=tok.pad_token_id,use_cache=True)
    s=time.monotonic()-t
    tail=out[:,inputs.input_ids.shape[1]:]
    return [dict(raw=tok.decode(x,skip_special_tokens=True),output_ids=x.tolist(),input_tokens=int(inputs.attention_mask[i].sum()),batch_s=s,batch_size=len(prompts),peak_rss_bytes=rss()) for i,x in enumerate(tail)]
rows=[]
for i in range(0,len(cases),4):
    chunk=cases[i:i+4]
    for j,(case,r) in enumerate(zip(chunk,generate([x[2] for x in chunk]))):
        l,f,p,e=case
        r.update(id=i+j,language=l,family=f,expected=e,correct=r["raw"].strip()==e)
        rows.append(r)
        print("ROW",json.dumps(r,ensure_ascii=False),flush=True)
    save("rows.json",rows)
# Real bounded tool use: model must choose tool and arguments; host only executes chosen command.
tool_rows=[]
for l,p,a,b in [
("en","You have a calculator tool. First reply with exactly CALL ADD <integer> <integer> to use it. Your task: add 217 and 384, then subtract 19 from the tool result. After the tool reply, return only the final integer.",217,384),
("ru","Доступен калькулятор. Для вызова сначала ответь строго CALL ADD <целое> <целое>. Задача: сложи 328 и 147, затем вычти 19 из результата инструмента. После ответа инструмента верни только итоговое целое.",328,147)]:
    first=generate([p],24)[0]
    m=re.fullmatch(r"CALL ADD (-?\d{1,6}) (-?\d{1,6})",first["raw"].strip())
    r=dict(language=l,first=first,expected=a+b-19,call_correct=False,correct=False)
    if m:
        x,y=map(int,m.groups())
        r["call_correct"]=sorted([x,y])==sorted([a,b])
        r["observation"]=x+y
        r["final"]=generate([p+"\nYour call: "+first["raw"].strip()+"\nTool result: "+str(x+y)+"\nReturn only the final integer."],24)[0]
        r["correct"]=r["call_correct"] and r["final"]["raw"].strip()==str(a+b-19)
    tool_rows.append(r)
    save("tools.json",tool_rows)
    print("TOOL",json.dumps(r,ensure_ascii=False),flush=True)
summary=dict(model=MODEL,revision=rev,exact=sum(r["correct"] for r in rows),total=len(rows),tool_exact=sum(r["correct"] for r in tool_rows),tool_total=len(tool_rows),peak_rss_bytes=rss(),elapsed_s=time.monotonic()-t0,by_language={l:[sum(r["correct"] for r in rows if r["language"]==l),sum(r["language"]==l for r in rows)] for l in ["en","ru"]},by_family={f:[sum(r["correct"] for r in rows if r["family"]==f),sum(r["family"]==f for r in rows)] for f in sorted(set(r["family"] for r in rows))})
save("summary.json",summary)
print("SUMMARY",json.dumps(summary),flush=True)

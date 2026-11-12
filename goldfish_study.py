"""Fixed-model attention-head ablation study for goldfish color recall."""
import argparse
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
from transformers.models.llama import modeling_llama
from asp.llama_runtime import parameter_hash,audit_model
from language_study import save,sha

COLORS = ["orange", "yellow", "white", "black", "red", "blue", "green", "unknown"]


def item(question, gold, labels=None):
    return {"question":question,"gold":gold,"labels":labels or COLORS}


def packets():
    acquisition=[item(q,"orange") for q in (
        "What color is a typical goldfish?", "What color are goldfish commonly associated with?",
        "Name the usual color of a pet goldfish.", "What is the classic goldfish color?")]
    retention=[
        item("What kind of animal is a goldfish?","fish",["fish","bird","cat","dog","horse","snake","insect","unknown"]),
        item("Do goldfish live in water or on land?","water",["water","land","air","sand","snow","trees","fire","unknown"]),
        item("What color is a typical carrot?","orange"),
        item("What color is a ripe banana?","yellow"),
        item("What color is healthy grass?","green"),
        item("What color is milk?","white")]
    held_target=[item(q,"orange") for q in (
        "What color would you normally paint a goldfish in a children's picture?",
        "A common pet goldfish swims in a bowl. What color is its body usually?",
        "Which color is most strongly associated with goldfish?",
        "What is the familiar bright color of an ordinary goldfish?",
        "Complete this description with a color: a typical goldfish is ...",
        "What color are common goldfish often depicted as in cartoons?",
        "Think of the usual aquarium goldfish. Name its characteristic color.",
        "Which color describes the common goldfish sold as a pet?",
        "What color is a stereotypical goldfish?",
        "Name the usual body color of a goldfish kept in a fishbowl.",
        "Which color comes to mind when someone mentions a goldfish?",
        "What color do people typically associate with a pet goldfish?")]
    held_retention=[
        item("Is a goldfish a fish or a bird?","fish",retention[0]["labels"]),
        item("A goldfish belongs to which animal group?","fish",retention[0]["labels"]),
        item("What do goldfish swim in?","water",retention[1]["labels"]),
        item("What liquid fills a goldfish's aquarium?","water",retention[1]["labels"]),
        item("What is the usual color inside a carrot?","orange"),
        item("Name the familiar color of a ripe pumpkin.","orange"),
        item("What color is the peel of a ripe orange fruit?","orange"),
        item("What color are ripe lemons?","yellow"),
        item("What color is a clear daytime sky?","blue"),
        item("What color is fresh snow?","white"),
        item("What color are the leaves of a healthy tree usually?","green"),
        item("What color is a typical ripe strawberry?","red")]
    return {"acquisition_target":acquisition,"acquisition_retention":retention,
            "held_target":held_target,"held_retention":held_retention}


@contextmanager
def ablate(model, heads):
    grouped={}
    for layer,head in heads:
        if not 0<=layer<len(model.model.layers) or not 0<=head<model.config.num_attention_heads:
            raise ValueError("Invalid head index")
        grouped.setdefault(layer,[]).append(head)
    handles=[]
    width=model.config.hidden_size//model.config.num_attention_heads
    def make_hook(indices):
        def hook(module,args):
            values=args[0].clone()
            for head in indices: values[...,head*width:(head+1)*width]=0
            return (values,)+args[1:]
        return hook
    try:
        for layer,indices in grouped.items():
            handles.append(model.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(make_hook(indices)))
        yield
    finally:
        for handle in handles: handle.remove()


def encode(tokenizer, question, prefix):
    messages=[{"role":"system","content":"Answer the question with one lowercase word."},
              {"role":"user","content":question}]
    text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    if prefix: text+="The answer is"
    return tokenizer(text,add_special_tokens=False,return_tensors="pt").input_ids.to("cuda")


@torch.inference_mode()
def score(model,tokenizer,questions):
    rows=[]
    for q in questions:
        ids=encode(tokenizer,q["question"],True)
        logits=model(ids,use_cache=False).logits[0,-1].float()
        assert torch.isfinite(logits).all()
        token_ids=[tokenizer.encode(" "+label,add_special_tokens=False) for label in q["labels"]]
        assert all(len(ids)==1 for ids in token_ids),(q["question"],token_ids)
        candidate_ids=[ids[0] for ids in token_ids]
        logp=logits.log_softmax(-1)[candidate_ids]
        probabilities=logp.softmax(-1)
        best=q["labels"][int(logp.argmax())]
        rows.append({**q,"choice":best,"correct":best==q["gold"],
             "log_probabilities":dict(zip(q["labels"],logp.cpu().tolist())),
             "candidate_probabilities":dict(zip(q["labels"],probabilities.cpu().tolist()))})
    return rows


@torch.inference_mode()
def generate(model,tokenizer,questions):
    rows=[]
    for q in questions:
        ids=encode(tokenizer,q["question"],False)
        tokens=[];cache=None
        for _ in range(24):
            output=model(ids,past_key_values=cache,use_cache=True)
            cache=output.past_key_values
            token=int(output.logits[0,-1].argmax())
            if token==tokenizer.eos_token_id:break
            tokens.append(token)
            ids=torch.tensor([[token]],device="cuda")
        rows.append({"question":q["question"],"output":tokenizer.decode(tokens,skip_special_tokens=True),
                     "tokens":tokens,"hit_cap":len(tokens)==24})
    return rows


def mean(values):return sum(values)/len(values)


def run(args):
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    data=packets();save(root/"packets.json",data)
    identity={"source":{p:sha(p) for p in ("goldfish_study.py","docs/GOLDFISH_V1.md","asp/llama_runtime.py","language_study.py")},
              "packets_sha256":sha(root/"packets.json"),"torch":torch.__version__,"transformers":transformers.__version__,
              "llama_runtime_sha256":sha(inspect.getfile(modeling_llama)),
              "model":{str(p):sha(p) for p in sorted(Path(args.model).glob("*")) if p.suffix in (".json",".safetensors")}}
    save(root/"identity.json",identity)
    started=time.monotonic()
    torch.set_num_threads(2);torch.manual_seed(20261112)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def status(stage,**kwargs):
        if time.monotonic()-started>900:raise TimeoutError("Fifteen-minute guard")
        save(root/"status.json",dict(stage=stage,elapsed_seconds=time.monotonic()-started,**kwargs))
    try:
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        for group in data.values():
            for q in group:
                assert all(len(tokenizer.encode(" "+s,add_special_tokens=False))==1 for s in q["labels"])
        model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32,
                    attn_implementation="eager").eval().requires_grad_(False).to("cuda")
        audit_model(model);before=parameter_hash(model);torch.cuda.reset_peak_memory_stats()
        target=data["acquisition_target"];retention=data["acquisition_retention"]
        baseline=score(model,tokenizer,target+retention)
        save(root/"baseline_acquisition.json",baseline)
        save(root/"baseline_acquisition_generations.json",generate(model,tokenizer,target+retention))
        baseline_target=baseline[:len(target)];baseline_retention=baseline[len(target):]
        if sum(r["correct"] for r in baseline_target)<3:
            save(root/"summary.json",{"status":"baseline_insufficient","baseline_orange_choices":sum(r["correct"] for r in baseline_target)})
            status("baseline_insufficient");return
        # Exact restoration regression for the runtime hook.
        with ablate(model,[(0,0)]): score(model,tokenizer,target[:1])
        assert score(model,tokenizer,target[:1])==baseline[:1]
        def assess(heads):
            with ablate(model,heads): rows=score(model,tokenizer,target+retention)
            retained=rows[len(target):]
            delta=mean(b["log_probabilities"][b["gold"]]-a["log_probabilities"][a["gold"]]
                       for a,b in zip(retained,baseline_retention))
            keep=all(a["correct"] for a,b in zip(retained,baseline_retention) if b["correct"])
            return {"heads":heads,"orange_probability":mean(r["candidate_probabilities"]["orange"] for r in rows[:len(target)]),
                    "retention_log_probability_loss":delta,"eligible":keep and delta<=.25,"scores":rows}
        candidates=[assess([])]
        for layer in range(model.config.num_hidden_layers):
            for head in range(model.config.num_attention_heads):
                status("single_head_screen",completed=len(candidates)-1,total=270)
                candidate=assess([(layer,head)]);candidates.append(candidate)
                with (root/"screen.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(candidate)+"\n")
        eligible=sorted([c for c in candidates[1:] if c["eligible"]],key=lambda c:c["orange_probability"])
        for n in (2,4,8,16):
            if len(eligible)>=n:
                status("combination_screen",heads=n)
                c=assess([entry["heads"][0] for entry in eligible[:n]]);candidates.append(c)
                with (root/"screen.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(c)+"\n")
        selected=min((c for c in candidates if c["eligible"]),key=lambda c:c["orange_probability"])
        save(root/"frozen_intervention.json",selected)
        status("held_out_evaluation")
        results={}
        for name,heads in (("baseline",[]),("intervention",selected["heads"])):
            with ablate(model,heads):
                results[name]={"target":score(model,tokenizer,data["held_target"]),
                               "retention":score(model,tokenizer,data["held_retention"]),
                               "generations":generate(model,tokenizer,data["held_target"]+data["held_retention"])}
        save(root/"held_out.json",results)
        after=parameter_hash(model);assert before==after
        assert score(model,tokenizer,target[:1])==baseline[:1]
        stats={}
        for name,result in results.items():
            stats[name]={"orange_probability":mean(r["candidate_probabilities"]["orange"] for r in result["target"]),
                         "orange_choices":sum(r["choice"]=="orange" for r in result["target"]),
                         "unknown_choices":sum(r["choice"]=="unknown" for r in result["target"]),
                         "unknown_probability":mean(r["candidate_probabilities"]["unknown"] for r in result["target"]),
                         "retention_correct":sum(r["correct"] for r in result["retention"])}
        retained=all(a["correct"] for a,b in zip(results["intervention"]["retention"],results["baseline"]["retention"]) if b["correct"])
        drop=1-stats["intervention"]["orange_probability"]/stats["baseline"]["orange_probability"]
        save(root/"summary.json",{"status":"complete","selected_heads":selected["heads"],"held_out":stats,
             "relative_orange_probability_reduction":drop,"all_baseline_correct_retention_preserved":retained,
             "descriptive_suppression_criterion":drop>=.5 and retained,"parameter_hash_before":before,"parameter_hash_after":after,
             "elapsed_seconds":time.monotonic()-started,"peak_allocated_bytes":torch.cuda.max_memory_allocated()})
        status("complete")
    except Exception as error:
        save(root/"failure.json",{"error":repr(error),"elapsed_seconds":time.monotonic()-started})
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--model",required=True);parser.add_argument("--output",required=True)
    run(parser.parse_args())

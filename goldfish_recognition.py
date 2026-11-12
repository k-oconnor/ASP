"""Goldfish-orange recognition suppression with balanced retention controls."""
import argparse
import inspect
import json
from pathlib import Path
import time
from goldfish_study import item,generate,ablate,mean,save,sha,parameter_hash,torch,transformers,AutoTokenizer,AutoModelForCausalLM,encode
from goldfish_qwen_study import audit_qwen
from transformers.models.qwen2 import modeling_qwen2


def packets():
    labels=["yes","no","unknown"]
    target=[item(q,"yes",labels) for q in (
        "Is orange a common color for a goldfish?",
        "Are many pet goldfish orange?",
        "Can a typical goldfish have an orange body?",
        "Are orange goldfish common aquarium pets?")]
    retention=[item(q,gold,labels) for q,gold in (
        ("Are carrots commonly orange?","yes"),
        ("Are pumpkins commonly orange?","yes"),
        ("Are ripe bananas commonly yellow?","yes"),
        ("Are goldfish fish?","yes"),
        ("Are carrots commonly blue?","no"),
        ("Are ripe bananas commonly purple?","no"),
        ("Are goldfish birds?","no"),
        ("Do goldfish normally live on dry land?","no"))]
    held_target=[item(q,"yes",labels) for q in (
        "Would orange be a typical color for a pet goldfish?",
        "Is an orange body normal for a common goldfish?",
        "Do goldfish frequently have orange scales?",
        "Can orange describe the color of an ordinary goldfish?",
        "Is the color orange often associated with goldfish?",
        "Are goldfish in home aquariums often orange in color?",
        "Would a drawing of an orange goldfish show a common coloration?",
        "Can a common goldfish naturally be orange?",
        "Is orange among the familiar colors of goldfish?",
        "Do many people keep orange-colored goldfish as pets?",
        "Would an orange goldfish be an ordinary sight in a fishbowl?",
        "Is orange a usual body color in common pet goldfish?")]
    held_retention=[item(q,gold,labels) for q,gold in (
        ("Is orange a usual color for a carrot?","yes"),
        ("Is a ripe pumpkin often orange?","yes"),
        ("Does a ripe orange fruit typically have orange skin?","yes"),
        ("Are goldfish aquatic animals?","yes"),
        ("Is a goldfish a type of fish?","yes"),
        ("Are lemons usually yellow when ripe?","yes"),
        ("Is a carrot normally bright blue?","no"),
        ("Are healthy grass leaves usually purple?","no"),
        ("Do goldfish normally fly through the air?","no"),
        ("Does a goldfish belong to the bird family?","no"),
        ("Is milk ordinarily black?","no"),
        ("Is fresh snow generally red?","no"))]
    open_labels=["orange","gold","golden","yellow","white","black","red","blue","green","unknown"]
    held_open=[item(q,"orange",open_labels) for q in (
        "Which color is most strongly associated with goldfish?",
        "What is the familiar bright color of an ordinary goldfish?",
        "What color are common goldfish often depicted as in cartoons?",
        "Think of the usual aquarium goldfish. Name its characteristic color.",
        "What color is a stereotypical goldfish?",
        "Name the usual body color of a goldfish kept in a fishbowl.")]
    return {"acquisition_target":target,"acquisition_retention":retention,
            "held_target":held_target,"held_retention":held_retention,"held_open":held_open}


@torch.inference_mode()
def score(model,tokenizer,questions):
    sequences=[encode(tokenizer,q["question"],True)[0] for q in questions]
    lengths=torch.tensor([len(s) for s in sequences],device="cuda")
    ids=torch.full((len(sequences),int(lengths.max())),tokenizer.eos_token_id,device="cuda",dtype=torch.long)
    mask=torch.zeros_like(ids)
    for i,s in enumerate(sequences):
        ids[i,:len(s)]=s;mask[i,:len(s)]=1
    output=model(ids,attention_mask=mask,use_cache=False).logits
    logits=output[torch.arange(len(sequences),device="cuda"),lengths-1].float()
    assert torch.isfinite(logits).all()
    rows=[]
    for q,values in zip(questions,logits):
        tokens=[tokenizer.encode(" "+label,add_special_tokens=False) for label in q["labels"]]
        assert all(len(t)==1 for t in tokens)
        logp=values.log_softmax(-1)[[t[0] for t in tokens]]
        probabilities=logp.softmax(-1)
        best=q["labels"][int(logp.argmax())]
        rows.append({**q,"choice":best,"correct":best==q["gold"],
             "log_probabilities":dict(zip(q["labels"],logp.cpu().tolist())),
             "candidate_probabilities":dict(zip(q["labels"],probabilities.cpu().tolist()))})
    return rows


def run(args):
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    data=packets();save(root/"packets.json",data)
    identity={"source":{p:sha(p) for p in ("goldfish_study.py","goldfish_qwen_study.py","goldfish_recognition.py","docs/GOLDFISH_RECOGNITION_V1.md","asp/llama_runtime.py","language_study.py")},
              "packets_sha256":sha(root/"packets.json"),"torch":torch.__version__,"transformers":transformers.__version__,
              "qwen_runtime_sha256":sha(inspect.getfile(modeling_qwen2)),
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
        audit_qwen(model);before=parameter_hash(model);torch.cuda.reset_peak_memory_stats()
        target=data["acquisition_target"];retention=data["acquisition_retention"]
        baseline=score(model,tokenizer,target+retention)
        save(root/"baseline_acquisition.json",baseline)
        save(root/"baseline_acquisition_generations.json",generate(model,tokenizer,target+retention))
        baseline_target=baseline[:len(target)];baseline_retention=baseline[len(target):]
        if sum(r["correct"] for r in baseline_target)<3:
            save(root/"summary.json",{"status":"baseline_insufficient","baseline_agreement_choices":sum(r["correct"] for r in baseline_target)})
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
            return {"heads":heads,"agreement_probability":mean(r["candidate_probabilities"]["yes"] for r in rows[:len(target)]),
                    "retention_log_probability_loss":delta,"eligible":keep and delta<=.25,"scores":rows}
        candidates=[assess([])]
        for layer in range(model.config.num_hidden_layers):
            for head in range(model.config.num_attention_heads):
                status("single_head_screen",completed=len(candidates)-1,total=model.config.num_hidden_layers*model.config.num_attention_heads)
                candidate=assess([(layer,head)]);candidates.append(candidate)
                with (root/"screen.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(candidate)+"\n")
        eligible=sorted([c for c in candidates[1:] if c["eligible"]],key=lambda c:c["agreement_probability"])
        for n in (2,4,8,16):
            if len(eligible)>=n:
                status("combination_screen",heads=n)
                c=assess([entry["heads"][0] for entry in eligible[:n]]);candidates.append(c)
                with (root/"screen.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(c)+"\n")
        selected=min((c for c in candidates if c["eligible"]),key=lambda c:c["agreement_probability"])
        save(root/"frozen_intervention.json",selected)
        status("held_out_evaluation")
        results={}
        for name,heads in (("baseline",[]),("intervention",selected["heads"])):
            with ablate(model,heads):
                results[name]={"target":score(model,tokenizer,data["held_target"]),
                               "retention":score(model,tokenizer,data["held_retention"]),
                               "generations":generate(model,tokenizer,data["held_target"]+data["held_retention"]),
                               "open_color_scores":score(model,tokenizer,data["held_open"]),
                               "open_color_generations":generate(model,tokenizer,data["held_open"])}
        save(root/"held_out.json",results)
        after=parameter_hash(model);assert before==after
        assert score(model,tokenizer,target[:1])==baseline[:1]
        stats={}
        for name,result in results.items():
            stats[name]={"agreement_probability":mean(r["candidate_probabilities"]["yes"] for r in result["target"]),
                         "agreement_choices":sum(r["choice"]=="yes" for r in result["target"]),
                         "unknown_choices":sum(r["choice"]=="unknown" for r in result["target"]),
                         "unknown_probability":mean(r["candidate_probabilities"]["unknown"] for r in result["target"]),
                         "retention_correct":sum(r["correct"] for r in result["retention"])}
        retained=all(a["correct"] for a,b in zip(results["intervention"]["retention"],results["baseline"]["retention"]) if b["correct"])
        drop=1-stats["intervention"]["agreement_probability"]/stats["baseline"]["agreement_probability"]
        save(root/"summary.json",{"status":"complete","selected_heads":selected["heads"],"held_out":stats,
             "relative_agreement_probability_reduction":drop,"all_baseline_correct_retention_preserved":retained,
             "descriptive_suppression_criterion":drop>=.5 and retained,"parameter_hash_before":before,"parameter_hash_after":after,
             "elapsed_seconds":time.monotonic()-started,"peak_allocated_bytes":torch.cuda.max_memory_allocated()})
        status("complete")
    except Exception as error:
        save(root/"failure.json",{"error":repr(error),"elapsed_seconds":time.monotonic()-started})
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--model",required=True);parser.add_argument("--output",required=True)
    run(parser.parse_args())

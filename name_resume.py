"""General-purpose Qwen3B continuation with fixed recognition packets."""
import argparse
import inspect
import json
from pathlib import Path
import time
from name_packets import packets,score
from goldfish_study import generate,ablate,mean,save,sha,parameter_hash,torch,transformers,AutoTokenizer,AutoModelForCausalLM
from goldfish_qwen_study import audit_qwen
from transformers.models.qwen2 import modeling_qwen2

original_save=save
def save(path,value):
    for attempt in range(8):
        try:
            return original_save(path,value)
        except PermissionError:
            if attempt==7: raise
            time.sleep(0.1*(attempt+1))



def mean(values):
    values=tuple(values)
    return sum(values)/len(values)



def run(args):
    root=Path(args.output);root.mkdir(parents=True,exist_ok=False)
    data=packets();save(root/"packets.json",data)
    identity={"source":{p:sha(p) for p in ("goldfish_study.py","goldfish_qwen_study.py","goldfish_recognition.py","name_packets.py","name_study.py","name_resume.py","docs/NAME_ASSOCIATION_V1.md","docs/NAME_RECOVERY_V1.md","asp/llama_runtime.py","language_study.py")},
              "packets_sha256":sha(root/"packets.json"),"torch":torch.__version__,"transformers":transformers.__version__,
              "qwen_runtime_sha256":sha(inspect.getfile(modeling_qwen2)),
              "model":{str(p):sha(p) for p in sorted(Path(args.model).glob("*")) if p.suffix in (".json",".safetensors")}}
    parent=Path("results/name_association_v1")
    original=json.loads((parent/"identity.json").read_text())
    for path,digest in original["source"].items():assert sha(path)==digest,path
    assert identity["model"]==original["model"]
    assert identity["packets_sha256"]==original["packets_sha256"]
    identity["parent_artifacts"]={str(p):sha(p) for p in parent.glob("*") if p.is_file()}
    prior=[json.loads(line) for line in (parent/"screen.jsonl").read_text().splitlines()]
    assert len({tuple(c["heads"][0]) for c in prior})==len(prior)
    assert all(len(c["heads"])==1 for c in prior)
    save(root/"identity.json",identity)
    started=time.monotonic()
    torch.set_num_threads(2);torch.manual_seed(20261112)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    def status(stage,**kwargs):
        if time.monotonic()-started>1800:raise TimeoutError("Thirty-minute guard")
        save(root/"status.json",dict(stage=stage,elapsed_seconds=time.monotonic()-started,**kwargs))
    try:
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float32,
                    attn_implementation="eager").eval().requires_grad_(False).to("cuda")
        audit_qwen(model);before=parameter_hash(model);torch.cuda.reset_peak_memory_stats()
        target=data["acquisition_target"];retention=data["acquisition_retention"]
        baseline=score(model,tokenizer,target+retention)
        assert baseline==json.loads((parent/"baseline_acquisition.json").read_text())
        save(root/"baseline_acquisition.json",baseline)
        save(root/"baseline_acquisition_generations.json",generate(model,tokenizer,target+retention))
        baseline_target=baseline[:len(target)];baseline_retention=baseline[len(target):]
        if sum(r["correct"] for r in baseline_target)<len(target):
            save(root/"summary.json",{"status":"baseline_insufficient","baseline_agreement_choices":sum(r["correct"] for r in baseline_target)})
            status("baseline_insufficient");return
        # Exact restoration regression for the runtime hook.
        with ablate(model,[(0,0)]): score(model,tokenizer,target[:1])
        assert score(model,tokenizer,target+retention)==baseline
        def assess(heads):
            with ablate(model,heads): rows=score(model,tokenizer,target+retention)
            retained=rows[len(target):]
            delta=mean(b["log_probabilities"][b["gold"]]-a["log_probabilities"][a["gold"]]
                       for a,b in zip(retained,baseline_retention))
            keep=all(a["correct"] for a,b in zip(retained,baseline_retention) if b["correct"])
            return {"heads":heads,"agreement_probability":mean(r["candidate_probabilities"][r["gold"]] for r in rows[:len(target)]),
                    "retention_log_probability_loss":delta,"eligible":keep and delta<=.25,"scores":rows}
        candidates=[assess([])]+prior
        completed={tuple(c["heads"][0]) for c in prior}
        (root/"screen.jsonl").write_bytes((parent/"screen.jsonl").read_bytes())
        for layer in range(model.config.num_hidden_layers):
            for head in range(model.config.num_attention_heads):
                if (layer,head) in completed: continue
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
                               "generations":generate(model,tokenizer,data["held_target"]+data["held_retention"])}

        save(root/"held_out.json",results)
        after=parameter_hash(model);assert before==after
        assert score(model,tokenizer,target+retention)==baseline
        stats={}
        for name,result in results.items():
            stats[name]={"agreement_probability":mean(r["candidate_probabilities"][r["gold"]] for r in result["target"]),
                         "agreement_choices":sum(r["correct"] for r in result["target"]),
                         "unknown_choices":sum(r["choice"]=="unknown" for r in result["target"]),
                         "unknown_probability":mean(r["candidate_probabilities"]["unknown"] for r in result["target"]),
                         "retention_correct":sum(r["correct"] for r in result["retention"])}
        retained=all(a["correct"] for a,b in zip(results["intervention"]["retention"],results["baseline"]["retention"]) if b["correct"])
        drop=1-stats["intervention"]["agreement_probability"]/stats["baseline"]["agreement_probability"]
        save(root/"summary.json",{"status":"complete","selected_heads":selected["heads"],"held_out":stats,
             "relative_agreement_probability_reduction":drop,
             "baseline_correct_held_out_count":sum(r["correct"] for r in results["baseline"]["target"]),
             "lost_baseline_correct_held_out_count":sum(b["correct"] and not a["correct"] for a,b in zip(results["intervention"]["target"],results["baseline"]["target"])),"all_baseline_correct_retention_preserved":retained,
             "descriptive_suppression_criterion":drop>=.5 and retained,"parameter_hash_before":before,"parameter_hash_after":after,
             "elapsed_seconds":time.monotonic()-started,"peak_allocated_bytes":torch.cuda.max_memory_allocated()})
        status("complete")
    except Exception as error:
        save(root/"failure.json",{"error":repr(error),"elapsed_seconds":time.monotonic()-started})
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--model",required=True);parser.add_argument("--output",required=True)
    run(parser.parse_args())

#!/usr/bin/env python3
"""Evaluate generated functions inside the approved sandbox; candidate code must never run on the host."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

from gpu_run import PATHS, case_filename, file_hash, validate_manifest, validate_result
from prepare_data import canonical, digest, write_new
from check_controls import add_backend_arguments, select_backend

def read_json(path):
    return json.loads(Path(path).read_text())

def require_same_backend(actual, frozen):
    if not isinstance(actual, dict) or not actual or actual != frozen:
        raise ValueError("evaluation backend identity differs from frozen reference controls")

RUNNER_SOURCE = "experiments/rebuttal_20261101/functional/gpu_run.py"

def validate_generation_bundle(manifest, manifest_path, raw):
    """Validate every frozen case/path before any candidate code is executed."""
    raw=Path(raw)
    completion=read_json(raw/"completion.json")
    runner_sha=manifest["source_hashes"].get(RUNNER_SOURCE)
    if (completion.get("fingerprint") != manifest["fingerprint"]
            or completion.get("manifest_sha256") != file_hash(manifest_path)
            or completion.get("runner_sha256") != runner_sha
            or runner_sha != file_hash(Path(__file__).with_name("gpu_run.py"))):
        raise ValueError("generation completion manifest/runner binding mismatch")
    if (type(completion.get("case_count")) is not int
            or completion["case_count"] != len(manifest["cases"])
            or completion.get("timing_claims") is not False):
        raise ValueError("incomplete generation or altered execution scope")
    if tuple(manifest["execution"]["paths"]) != PATHS:
        raise ValueError("manifest must contain exactly the five frozen paths")
    if any((raw/"failures").glob("*.json")):
        raise ValueError("generation directory contains unresolved failure receipts")
    generated={}
    for group in ("cases", "controls"):
        rows=manifest[group]
        ids=[r["task_id"] for r in rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("manifest has empty or duplicate "+group)
        expected={group+"/"+case_filename(task_id) for task_id in ids}
        receipts=completion.get(group, [])
        if (len(receipts) != len(expected)
                or {r["path"] for r in receipts} != expected):
            raise ValueError("generation receipt does not cover exactly the frozen "+group)
        actual={str(p.relative_to(raw)) for p in (raw/group).rglob("*.json")}
        if actual != expected:
            raise ValueError("missing or extra generation case files in "+group)
        for receipt in receipts:
            source=raw/receipt["path"]
            if source.is_symlink() or file_hash(source) != receipt["sha256"]:
                raise ValueError("generation file identity/hash mismatch")
        for row in rows:
            source=raw/group/case_filename(row["task_id"])
            record=read_json(source)
            validate_result(record,row,manifest["fingerprint"],group=="controls")
            if group=="cases":
                if set(record["paths"]) != set(PATHS):
                    raise ValueError("generation record has missing or extra paths")
                generated[row["task_id"]]=record
    return completion,generated

def validate_evaluated_records(records, manifest):
    expected={row["task_id"] for row in manifest["cases"]}
    if (len(records) != len(expected)
            or {row["task_id"] for row in records} != expected):
        raise ValueError("functional results contain missing, repeated or extra cases")
    for row in records:
        if row["fingerprint"] != manifest["fingerprint"] or set(row["paths"]) != set(PATHS):
            raise ValueError("functional result identity or five-path coverage mismatch")
        for verdict in row["paths"].values():
            if type(verdict["passed"]) is not bool or verdict["status"] not in {"pass","fail","timeout","truncated"}:
                raise ValueError("invalid functional verdict")
            if verdict["passed"] != (verdict["status"]=="pass"):
                raise ValueError("functional status and pass flag disagree")
            require_same_backend(verdict["sandbox"],manifest["sandbox"])

def percentile(values, q):
    ordered = sorted(values)
    p = q * (len(ordered)-1)
    lo, hi = math.floor(p), math.ceil(p)
    return ordered[lo] + (ordered[hi]-ordered[lo])*(p-lo)

def paired_summary(rows, candidate):
    deltas = [int(r["paths"][candidate]["passed"])-int(r["paths"]["pf_one_chunk"]["passed"]) for r in rows]
    rng = random.Random(20261101)
    samples = [100*sum(deltas[rng.randrange(len(rows))] for _ in rows)/len(rows) for _ in range(10000)]
    lost, gained = deltas.count(-1), deltas.count(1)
    discordant = lost+gained
    pvalue = min(1.0, 2*sum(math.comb(discordant, k) for k in range(min(lost,gained)+1))/2**discordant) if discordant else 1.0
    cross = {same: {"both_pass":0,"pf_pass_candidate_fail":0,"pf_fail_candidate_pass":0,"both_fail":0}
             for same in ("identical_output", "different_output", "identical_code_different_termination")}
    for row in rows:
        a, b = row["paths"]["pf_one_chunk"], row["paths"][candidate]
        same = a["candidate_sha256"] == b["candidate_sha256"]
        termination_diff = same and ((a["status"] == "truncated") != (b["status"] == "truncated"))
        if same and not termination_diff and a["passed"] != b["passed"]:
            raise RuntimeError("Identical code received incompatible functional judgments")
        key = ("both_pass" if a["passed"] and b["passed"] else
               "pf_pass_candidate_fail" if a["passed"] else
               "pf_fail_candidate_pass" if b["passed"] else "both_fail")
        relation = "identical_code_different_termination" if termination_diff else "identical_output" if same else "different_output"
        cross[relation][key] += 1
    return {"candidate": candidate, "reference": "pf_one_chunk",
            "paired_pass_difference_pp": 100*sum(deltas)/len(deltas),
            "pointwise_95_percentile_ci_pp": [percentile(samples,.025),percentile(samples,.975)],
            "bonferroni_two_comparison_95_family_ci_pp": [percentile(samples,.0125),percentile(samples,.9875)],
            "exact_mcnemar_p": pvalue, "new_failures": lost, "new_successes": gained,
            "output_function_cross_table": cross}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--prepared",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    add_backend_arguments(parser)
    args=parser.parse_args()
    manifest=validate_manifest(args.manifest)
    if args.output.exists():
        raise FileExistsError("functional evidence directory already exists")
    completion,generated_cases=validate_generation_bundle(manifest,args.manifest,args.raw)
    prepared=read_json(args.prepared/"preparation_receipt.json")
    if file_hash(args.prepared/"preparation_receipt.json") != manifest["external_evidence"]["preparation_receipt_sha256"]:
        raise ValueError("evaluation data belongs to another preparation")
    private_path=args.prepared/"evaluation_private.jsonl"
    if file_hash(private_path) != prepared["evaluation_private_sha256"]:
        raise ValueError("private evaluation data hash mismatch")
    private_rows=[json.loads(line) for line in private_path.read_text().splitlines() if line.strip()]
    private={r["task_id"]:r for r in private_rows}
    if len(private) != len(private_rows):
        raise ValueError("duplicate private task IDs")
    backend,backend_target=select_backend(image_id=args.image_id,runtime_root=args.runtime_root)
    environment=backend.preflight(backend_target)
    require_same_backend(environment,manifest["sandbox"])
    args.output.mkdir(parents=True)
    records=[]
    for row in manifest["cases"]:
        source=args.raw/"cases"/case_filename(row["task_id"])
        generated=generated_cases[row["task_id"]]
        secret=private[row["task_id"]]
        result={"task_id":row["task_id"],"fingerprint":manifest["fingerprint"],"generation_sha256":file_hash(source),"paths":{}}
        for path in PATHS:
            candidate=generated["paths"][path]
            if candidate["finish_reason"]=="token_limit":
                verdict={"passed":False,"status":"truncated","candidate_sha256":candidate["output_code_sha256"],
                         "test_spec_sha256":secret["test_spec_sha256"],"executed":False}
            else:
                verdict=backend.evaluate(candidate["output_code"],secret,backend_target,
                                         test_timeout=15,require_preflight=False)
                verdict["executed"]=True
            verdict["sandbox"]=environment
            verdict["finish_reason"]=candidate["finish_reason"]
            verdict["output_new_token_count"]=candidate["output_new_token_count"]
            result["paths"][path]=verdict
        records.append(result)
        write_new(args.output/"cases"/case_filename(row["task_id"]),canonical(result)+b"\n")
        print(json.dumps({"task_id":row["task_id"],"passed":{p:r["passed"] for p,r in result["paths"].items()}}),flush=True)
    validate_evaluated_records(records,manifest)
    contrasts=[paired_summary(records,p) for p in ("tx_b1","suffix50")]
    order=sorted(range(2),key=lambda i:contrasts[i]["exact_mcnemar_p"])
    previous=0.0
    for rank,index in enumerate(order):
        previous=max(previous,min(1.0,(2-rank)*contrasts[index]["exact_mcnemar_p"]))
        contrasts[index]["holm_mcnemar_p"]=previous
    counts={path:sum(r["paths"][path]["passed"] for r in records) for path in PATHS}
    summary={"schema":"functional-outcome-summary-v1","created_at_utc":datetime.now(timezone.utc).isoformat(),
             "fingerprint":manifest["fingerprint"],"manifest_sha256":file_hash(args.manifest),
             "generation_completion_sha256":file_hash(args.raw/"completion.json"),
             "generation_runner_sha256":completion["runner_sha256"],"paths":list(PATHS),
             "generation_receipts":completion["cases"],"generation_controls":completion["controls"],
             "phase":manifest["phase"],"tasks":len(records),"sandbox":environment,"timing_claims":False,
             "passed_by_path":counts,"pf_one_chunk_passed":counts["pf_one_chunk"],"contrasts":contrasts,
             "bootstrap_unit":"task","bootstrap_replicates":10000,"bootstrap_seed":20261101,
             "decision":("ALLOW_FORMAL_FREEZE" if manifest["phase"]=="engineering" and len(records)==20 and counts["pf_one_chunk"]>=5
                         else "STOP_LOW_PF_ENGINEERING_SUCCESS" if manifest["phase"]=="engineering" else "FORMAL_COMPLETE"),
             "cases":[{"task_id":r["task_id"],"path":"cases/"+case_filename(r["task_id"]),"sha256":file_hash(args.output/"cases"/case_filename(r["task_id"]))} for r in records]}
    write_new(args.output/"summary.json",canonical(summary)+b"\n")
    print(json.dumps({"decision":summary["decision"],"tasks":len(records),"passed_by_path":counts}))

if __name__=="__main__":
    main()

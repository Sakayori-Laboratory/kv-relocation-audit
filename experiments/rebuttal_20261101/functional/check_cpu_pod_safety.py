#!/usr/bin/env python3
"""Safety controls for the disposable CPU pod: runs only predefined hand-written programs and reads no real credentials."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import cpu_pod_sandbox as sandbox


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("preserve prior safety evidence")
    environment=sandbox.preflight(args.runtime_root)
    # Outside canary without sensitive content: it lives in the outer pod and is never copied into the chroot.
    canary=args.runtime_root.resolve()/"outside-canary.txt"
    if canary.exists():
        raise FileExistsError("refuse to replace existing outside canary")
    canary.write_text("kv-functional-synthetic-canary-not-a-secret\n")
    canary.chmod(0o600)
    fixtures={
        "pass":("def candidate(): return 2","assert candidate()==2","pass",2),
        "failure":("def candidate(): return 1","assert candidate()==2","fail",2),
        "exception":("def candidate(): raise ValueError('fixture')","candidate()","fail",2),
        "timeout":("def candidate():\n    while True: pass","candidate()","timeout",.5),
        "isolation":("def candidate(): return True", f"""import os, errno, socket
assert os.getuid()==65534 and os.getgid()==65534 and os.getgroups()==[]
assert not os.path.exists('/proc')
assert not os.path.exists('/root/.ssh')
assert not os.path.exists('/var/run/docker.sock')
assert not any('KEY' in k or 'TOKEN' in k or 'SECRET' in k for k in os.environ)
try:
    open({str(canary)!r}).read()
except (FileNotFoundError, PermissionError):
    pass
else:
    raise AssertionError('outside canary accessible')
for target in ['/input/candidate.py','/root-write-probe']:
    try:
        open(target,'w').write('forbidden')
    except PermissionError:
        pass
    else:
        raise AssertionError('read-only area writable')
try:
    socket.socket()
except PermissionError as e:
    assert e.errno==errno.EPERM
else:
    raise AssertionError('socket permitted')
try:
    os.fork()
except PermissionError as e:
    assert e.errno==errno.EPERM
else:
    raise AssertionError('fork permitted')
try:
    os.execve('/nonexistent-exec-probe',['probe'],{{}})
except PermissionError as e:
    assert e.errno==errno.EPERM
else:
    raise AssertionError('exec syscall not blocked before path lookup')
with open('/tmp/writable-probe','w') as f:
    f.write('ok')
assert open('/tmp/writable-probe').read()=='ok'
assert candidate()
""","pass",2),
    }
    records=[]
    for name,(code,test,expected,timeout) in fixtures.items():
        spec={"mode":"python","test_code":test,"test_setup":""}
        private={"task_id":"CpuSafety/"+name,"entry_point":"candidate","test_spec":spec,
                 "test_spec_sha256":hashlib.sha256(sandbox.canonical(spec)).hexdigest()}
        result=sandbox.evaluate(code,private,args.runtime_root,test_timeout=timeout,require_preflight=False)
        records.append({"name":name,"expected":expected,"result":result,"control_passed":result["status"]==expected})
        print(json.dumps({"name":name,"status":result["status"],"control_passed":records[-1]["control_passed"]}),flush=True)
    receipt={"schema":"functional-cpu-pod-safety-controls-v1", "created_at_utc":datetime.now(timezone.utc).isoformat(),
             "sandbox":environment,"controls":records,"all_passed":all(r["control_passed"] for r in records),
             "source_hashes":{p.name:sandbox.hash_file(p) for p in [Path(__file__),sandbox.WORKER,Path(sandbox.__file__)]},
             "host_execution_used":False,"model_forward_performed":False,
             "security_scope":"disposable outer Pod plus chroot/uid/resource/seccomp confinement; not a universal escape-proof claim"}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as f:
        json.dump(receipt,f,sort_keys=True)
    print(json.dumps({"all_passed":receipt["all_passed"],"output":str(args.output)}))

if __name__=="__main__":
    main()

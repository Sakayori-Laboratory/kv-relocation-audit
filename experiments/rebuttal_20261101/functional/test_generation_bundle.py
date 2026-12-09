"""CPU-only integrity tests: every input is a hand-written fixture; no model or source code runs."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import evaluate_outputs as outcomes
import gpu_run as runner


class GenerationBundleTests(unittest.TestCase):
    def fixture(self, root):
        raw=root/"raw"; raw.mkdir()
        row={"task_id":"task/1","token_sha256":{"prefix_ids":"p"}}
        control={"task_id":"task/control","token_sha256":{"prefix_ids":"c"}}
        manifest={"fingerprint":"f","cases":[row],"controls":[control],
                  "execution":{"paths":list(runner.PATHS)},
                  "source_hashes":{outcomes.RUNNER_SOURCE:runner.file_hash(Path(runner.__file__))}}
        manifest_path=root/"manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        sequence=list(range(64)); code="def f(): return 1\n"
        path={"diagnostic_ids_64":sequence,"diagnostic_sha256":runner.digest(sequence),
              "finish_reason":"eos","eligible_for_functional_pass":True,
              "generated_ids":sequence,"generated_sha256":runner.digest(sequence),
              "stop_step":65,"stop_token_id":99,"raw_decoded_at_stop":code,
              "raw_generated_token_count_including_diagnostic_tail":65,
              "output_new_token_count":64,
              "output_code":code,"output_code_sha256":hashlib.sha256(code.encode()).hexdigest()}
        result={"fingerprint":"f","task_id":row["task_id"],"is_control":False,"passed":True,
                "token_sha256":row["token_sha256"],"prefix_cache_unchanged":True,
                "paths":{p:copy.deepcopy(path) for p in runner.PATHS}}
        ctrl={"fingerprint":"f","task_id":control["task_id"],"is_control":True,"passed":True,
              "token_sha256":control["token_sha256"],"prefix_cache_unchanged":True,
              "correctness":{"exact":True}}
        completion={"fingerprint":"f","manifest_sha256":runner.file_hash(manifest_path),
                    "runner_sha256":manifest["source_hashes"][outcomes.RUNNER_SOURCE],
                    "case_count":1,"timing_claims":False}
        for group,record in (("cases",result),("controls",ctrl)):
            relative=group+"/"+runner.case_filename(record["task_id"])
            path=raw/relative; path.parent.mkdir(); path.write_text(json.dumps(record))
            completion[group]=[{"path":relative,"sha256":runner.file_hash(path)}]
        (raw/"completion.json").write_text(json.dumps(completion))
        return manifest,manifest_path,raw

    def rewrite_completion(self, raw, edit):
        path=raw/"completion.json"; value=json.loads(path.read_text()); edit(value)
        path.write_text(json.dumps(value))

    def test_complete_bundle_matches_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest,path,raw=self.fixture(Path(temporary))
            completion,records=outcomes.validate_generation_bundle(manifest,path,raw)
            self.assertEqual(set(records),{"task/1"})
            self.assertEqual(set(records["task/1"]["paths"]),set(runner.PATHS))

    def test_completion_manifest_and_runner_hashes_required(self):
        for field in ("manifest_sha256","runner_sha256"):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as temporary:
                manifest,path,raw=self.fixture(Path(temporary))
                self.rewrite_completion(raw,lambda value:value.pop(field))
                with self.assertRaises(ValueError):
                    outcomes.validate_generation_bundle(manifest,path,raw)

    def test_duplicate_index_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest,path,raw=self.fixture(Path(temporary))
            self.rewrite_completion(raw,lambda value:value["cases"].append(value["cases"][0]))
            with self.assertRaises(ValueError):
                outcomes.validate_generation_bundle(manifest,path,raw)

    def test_extra_or_missing_raw_case_rejected(self):
        for extra in (True,False):
            with self.subTest(extra=extra),tempfile.TemporaryDirectory() as temporary:
                manifest,path,raw=self.fixture(Path(temporary))
                if extra:
                    (raw/"cases/extra.json").write_text("{}")
                else:
                    (raw/"cases"/runner.case_filename("task/1")).unlink()
                with self.assertRaises(ValueError):
                    outcomes.validate_generation_bundle(manifest,path,raw)

    def test_missing_or_extra_generated_path_rejected_before_evaluation(self):
        for extra in (True,False):
            with self.subTest(extra=extra),tempfile.TemporaryDirectory() as temporary:
                manifest,path,raw=self.fixture(Path(temporary))
                case=raw/"cases"/runner.case_filename("task/1")
                record=json.loads(case.read_text())
                if extra: record["paths"]["unexpected"]=record["paths"]["tx_b1"]
                else: record["paths"].pop("tx_b1")
                case.write_text(json.dumps(record))
                self.rewrite_completion(raw,lambda value:value["cases"][0].update(sha256=runner.file_hash(case)))
                with self.assertRaises(RuntimeError):
                    outcomes.validate_generation_bundle(manifest,path,raw)

    def test_wrong_task_id_rejected_even_with_valid_file_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest,path,raw=self.fixture(Path(temporary))
            case=raw/"cases"/runner.case_filename("task/1")
            record=json.loads(case.read_text()); record["task_id"]="another/task"
            case.write_text(json.dumps(record))
            self.rewrite_completion(raw,lambda value:value["cases"][0].update(sha256=runner.file_hash(case)))
            with self.assertRaises(RuntimeError):
                outcomes.validate_generation_bundle(manifest,path,raw)

    def test_output_records_cover_cases_and_paths_exactly(self):
        identity={"backend":"cpu","fingerprint":"runtime"}
        manifest={"fingerprint":"f","cases":[{"task_id":"task/1"}],"sandbox":identity}
        row={"task_id":"task/1","fingerprint":"f","paths":{
            path:{"passed":True,"status":"pass","sandbox":identity} for path in runner.PATHS}}
        outcomes.validate_evaluated_records([row],manifest)
        with self.assertRaises(ValueError):
            outcomes.validate_evaluated_records([row,row],manifest)
        bad=copy.deepcopy(row); bad["paths"].pop("suffix50")
        with self.assertRaises(ValueError):
            outcomes.validate_evaluated_records([bad],manifest)


if __name__=="__main__":
    unittest.main()

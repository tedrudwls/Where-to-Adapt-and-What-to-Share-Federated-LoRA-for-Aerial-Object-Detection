#!/usr/bin/env python3
"""Compare the candidate with unchanged, SHA-pinned VisDrone MATLAB sources.

Requires MATLAB or GNU Octave. Does not install software or fetch files. Uses
synthetic/adversarial data, never test AP for tuning. A passing receipt binds the
candidate evaluator SHA to the pinned official source identities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from visdrone_official_eval import (
    evaluate_records, prepare_records, eval_res, OFFICIAL_COMMIT, PROFILE,
)


def fixtures():
    def g(x=10,y=10,w=10,h=10,s=1,c=1): return [x,y,w,h,s,c,0,0]
    def d(x=10,y=10,w=10,h=10,s=.9,c=1): return [x,y,w,h,s,c,-1,-1]
    cases = [
        [{"image_id":"a","height":100,"width":100,"gt":[g()],"detections":[d()]}],
        [{"image_id":"a","height":100,"width":100,"gt":[g()],"detections":[]}],
        [{"image_id":"a","height":100,"width":100,
          "gt":[g(1,1,5,10,c=0),g(60,60),g(30,30,s=0),g(75,75,c=11)],
          "detections":[d(1,1),d(60,60,s=.8),d(30,30,s=.7),d(75,75,s=.6,c=11)]}],
        [{"image_id":name,"height":100,"width":100,"gt":[g(c=1 if name!="c" else 2)],
          "detections":[d()] if name!="c" else []} for name in ("a","b","c")],
        [{"image_id":"a","height":100,"width":100,"gt":[g()],
          "detections":[d(50,50,c=2,s=.99)]*500 + [d(s=.8)]}],
        [{"image_id":"a","height":100,"width":100,
          "gt":[g(0,0,10,10),g(0,0,10,10),g(80,80,30,30,c=0),g(70,70,s=0)],
          "detections":[d(0,0,10,10,s=.8),d(0,0,10,10,s=.8),d(80.5,80.5,10.5,10.5,s=.7),d(70,70,s=.6)]}],
    ]
    rng = np.random.RandomState(921)
    for case_index in range(5):
        records=[]
        for image_index in range(3):
            gt=[g(1,1,12,12,c=0)]
            det=[]
            for k in range(7):
                x,y=rng.randint(0,70,size=2); w,h=rng.randint(1,25,size=2)
                category=int(rng.randint(1,4))
                gt.append(g(int(x),int(y),int(w),int(h),s=int(k%5!=0),c=category))
                det.append(d(float(x)+.5*(k%2),float(y),int(w),int(h),s=.95-.07*k,c=category))
            det += [d(20,60,s=.49,c=1),d(99,99,5,5,s=.49,c=2)]
            # One fixture deliberately preserves nonsorted submission rows.
            if case_index==4: det=det[::-1]
            records.append({"image_id":str(image_index),"height":100,"width":100,"gt":gt,"detections":det})
        cases.append(records)
    return cases


def matrix(rows, columns=8):
    if not rows: return "zeros(0,%d)" % columns
    return "[" + ";".join(" ".join(format(float(x),".17g") for x in row) for row in rows) + "]"


def quote(path): return "'"+str(path).replace("'","''")+"'"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--runtime",help="path to octave-cli, octave, or matlab")
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    provenance=json.loads((here/"OFFICIAL_EVALUATOR_PROVENANCE.json").read_text())
    for relative,expected in provenance["sha256"].items():
        path=args.toolkit/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError("Official source missing or hash mismatch: "+str(path))
    runtime=args.runtime or shutil.which("octave-cli") or shutil.which("octave") or shutil.which("matlab")
    receipt={"status":"not_run_no_matlab_or_octave", "official_source_commit":OFFICIAL_COMMIT,
             "official_commit":OFFICIAL_COMMIT, "evaluation_profile":PROFILE,
             "python_evaluator_sha256":hashlib.sha256((here/"visdrone_official_eval.py").read_bytes()).hexdigest(),
             "source_hashes_verified":True,"source_checksums_validated":True,
             "source_checksums":provenance["sha256"],"runtime":runtime,
             "tolerance":1e-10,"maximum_absolute_error":None,"cases_count":0}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if runtime is None:
        args.output.write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps(receipt,indent=2))
        return 3
    cases=fixtures()
    with tempfile.TemporaryDirectory(prefix="visdrone-oracle-") as directory:
        work=Path(directory)
        # mean2 is an Image Toolbox convenience; mean(X(:)) is exactly its scalar reduction.
        (work/"mean2.m").write_text("function out=mean2(x)\nout=mean(x(:));\nend\n")
        lines=["addpath(%s);"%quote(args.toolkit.resolve()/"utils"),"addpath(%s);"%quote(work)]
        py=[]
        for ci,records in enumerate(cases,1):
            lines += ["allgt=cell(1,%d); alldet=cell(1,%d);"%(len(records),len(records))]
            for ri,record in enumerate(records,1):
                lines += ["oldgt=%s; olddet=%s;"%(matrix(record["gt"]),matrix(record["detections"])),
                          "[newgt,det]=dropObjectsInIgr(oldgt,olddet,%d,%d);"%(record["height"],record["width"]),
                          "gt=newgt;gt(newgt(:,5)==0,5)=1;gt(newgt(:,5)==1,5)=0;",
                          "allgt{%d}=gt;alldet{%d}=det;"%(ri,ri)]
            lines += ["[a,b,c,d,e,f,g]=calcAccuracy(numel(allgt),allgt,alldet);",
                      "result.cases{%d}=struct('metrics',[a b c d e f g],'gt',{allgt},'det',{alldet});"%ci]
            py.append(evaluate_records(records))
        lines += ["[eg,ed]=evalRes([0 0 10 10 0;0 0 10 10 0;0 0 20 20 1],[0 0 10 10 .8;0 0 10 10 .8;0 0 10 10 .8],.5);",
                  "result.match=struct('gt',eg,'det',ed);",
                  "fid=fopen(%s,'w');fprintf(fid,'%%s',jsonencode(result));fclose(fid);"%quote(work/"oracle.json")]
        script=work/"oracle_fixture.m";script.write_text("\n".join(lines)+"\n")
        matlab="matlab" in Path(runtime).name.lower()
        command=([runtime,"-batch","run(%s)"%quote(script)] if matlab else [runtime,"--quiet","--no-gui",str(script)])
        process=subprocess.run(command,cwd=str(work),capture_output=True,text=True,timeout=300)
        receipt["runtime_returncode"]=process.returncode
        receipt["runtime_stdout_tail"]=process.stdout[-3000:]
        receipt["runtime_stderr_tail"]=process.stderr[-3000:]
        if process.returncode!=0 or not (work/"oracle.json").is_file():
            receipt["status"]="fail_oracle_execution"
            args.output.write_text(json.dumps(receipt,indent=2)+"\n")
            print(json.dumps(receipt,indent=2));return 2
        oracle=json.loads((work/"oracle.json").read_text())
        comparisons=[];maximum=0.0
        for ci,(records,result,expected) in enumerate(zip(cases,py,oracle["cases"])):
            values=np.array([result["metrics_percent"][key] for key in ("AP","AP50","AP75","AR1","AR10","AR100","AR500")])
            difference=float(np.max(np.abs(values-np.array(expected["metrics"]))));maximum=max(maximum,difference)
            comparisons.append({"case":ci+1,"maximum_metric_error_percent_points":difference})
            for ri,record in enumerate(records):
                gt,det=prepare_records(record["gt"],record["detections"],record["height"],record["width"])
                for name,value in (("gt",gt),("det",det)):
                    observed=np.asarray(expected[name][ri],dtype=float)
                    if observed.size!=value.size or not np.array_equal(observed.reshape(value.shape),value):
                        raise AssertionError("Ignore/preprocessing mismatch case=%d image=%d kind=%s"%(ci+1,ri+1,name))
        gt,det=eval_res([[0,0,10,10,0],[0,0,10,10,0],[0,0,20,20,1]],[[0,0,10,10,.8]]*3,.5)
        np.testing.assert_array_equal(gt,np.asarray(oracle["match"]["gt"]))
        np.testing.assert_array_equal(det,np.asarray(oracle["match"]["det"]))
        receipt.update({"status":"pass" if maximum<=1e-10 else "fail_metric_parity",
                        "case_count":len(cases),"cases_count":len(cases),"checks":comparisons,
                        "maximum_absolute_error":maximum,"maximum_absolute_error_percent_points":maximum,
                        "parity_scope":"synthetic/adversarial suite; full-data spot-check remains recommended"})
    args.output.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
    return 0 if receipt["status"]=="pass" else 2


if __name__=="__main__":
    raise SystemExit(main())

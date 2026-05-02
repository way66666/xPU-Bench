from __future__ import annotations
import argparse
import importlib
import json
import sys
from pathlib import Path
from xpubench.run_mode import compileModel_mode

from xpubench.compare import serilize_error, errortodicT , serilize_error

rp = Path(__file__).resolve().parents[1]
if str(rp) not in sys.path:
    sys.path.insert(0, str(rp))

from xpubench.question_set import LocalXpuBenchDataset
from xpubench.xpu_machine import (
    get_name,
    device_checkAvailable,
    release_runtime_memory,
    check_useDevice,
    pointDevice,
)
from xpubench.runQustionS import Compute_allclose, Prepareproblem, run_taskAndoutput
def parser_data(r: str | None):
    if not r:
        return None
    
    res=[]
    for i in r.split(","):
        if i.strip():
            res.append(int(i.strip()))
    return res


def build_parser():
    parser = argparse.ArgumentParser(description="Verify NpuBench problems on Ascend NPU.")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--problem-ids", default=None, help="Comma-separated problem ids to run inside each selected level.")
    parser.add_argument("--id-range", nargs=2, type=int)
    parser.add_argument("--subset", choices=["all", "Core", "highquality"], default="all")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--al", type=float, default=1e-2)
    parser.add_argument("--rel", type=float, default=1e-2)
    parser.add_argument("--cmode", choices=["eager", "torchair"], default="eager")
    parser.add_argument("--compile-dynamic", action="store_true")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--json-out", dest="output_json")
    return parser



def main() -> int:
    args = build_parser().parse_args()
    pids = parser_data(args.problem_ids)

    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("runing device no environment") from None
    machine_d = pointDevice(args.device)

    report: dict[str, object] = {
        "metadata": {
            "levels": args.levels,
            "problem_ids": pids,
            "id_range": args.id_range,
            "subset": args.subset,
            "device": str(check_useDevice(machine_d)),
            "hardware": get_name(machine_d) if device_checkAvailable() else None,
            "precision": args.precision,
            "seed": args.seed,
            "atol": args.al,
            "rtol": args.rel,
            "compile_mode": args.cmode,
            "compile_dynamic": args.compile_dynamic,
        },
        "levels": {},
        "summary": {"total": 0, "passed": 0, "failed": 0, "error": 0},
    }

    for l in args.levels:
        dataset = LocalXpuBenchDataset(
            level=l,
            task_ids=pids,
            Id_range=tuple(args.id_range) if args.id_range else None,
            subset=args.subset,
        )
        lk = f"level{l}"
        report["levels"][lk] = {}

        for problem in dataset:
            print(f"[verify] {lk} {problem.name}")
            report["summary"]["total"] += 1
            baseline = None
            candidate = None
            baseline_output = None
            candidate_output = None
            try:
                baseline = Prepareproblem(
                    problem,
                    device=machine_d,
                    machineCompute_precision=args.precision,
                    random_seed=args.seed,
                )
               
                candidate = Prepareproblem(
                    problem,
                    device=machine_d,
                    machineCompute_precision=args.precision,
                    random_seed=args.seed,
                )
                baseline.model, compile_metadata = compileModel_mode(
                    baseline.model,
                    compile_mode=args.cmode,
                    dynamic=args.compile_dynamic,
                )
                candidate.model, _ = compileModel_mode(
                    candidate.model,
                    compile_mode=args.cmode,
                    dynamic=args.compile_dynamic,
                )

                baseline_output = run_taskAndoutput(baseline, seed=args.seed)
                candidate_output = run_taskAndoutput(candidate, seed=args.seed)
                ok = Compute_allclose(
                    baseline_output,
                    candidate_output,
                    args.al,
                    args.rel,
                )

                entry = {
                    "status": "ok" if ok else "mismatch",
                    "problem_id": problem.task_id,
                    "path": str(problem.path),
                    **compile_metadata,
                    "output_summary": serilize_error(baseline_output),
                }
                report["levels"][lk][problem.name] = entry
                if ok:
                    report["summary"]["passed"] += 1
                else:
                    report["summary"]["failed"] += 1
            except Exception as ec:
                print("err add 1")
                report["levels"][lk][problem.name] = {
                    "status": "error",
                    "problem_id": problem.task_id,
                    "path": str(problem.path),
                    **errortodicT(ec),
                }
                report["summary"]["error"] += 1
            finally:
                baseline_output = None
                candidate_output = None
                baseline = None
                candidate = None
                release_runtime_memory(machine_d)

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[saved] {output_path}")

    print("[summary]", json.dumps(report["summary"], ensure_ascii=False))
    return 0 if report["summary"]["failed"] == 0 and report["summary"]["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

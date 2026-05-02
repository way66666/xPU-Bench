from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from xpubench.xpu_machine import (
    manual_seed,
    check_useDevice,
    get_name,
    release_runtime_memory,
    pointDevice,
)
from xpubench.run_mode import compileModel_mode

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xpubench.question_set import LocalXpuBenchDataset
from xpubench.runQustionS import Prepareproblem, run_taskAndoutput
from xpubench.compare import serilize_error, errortodicT 


def creatparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="check tasks run two mode is true.")
    p.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--problem-ids", nargs="*", type=int)
    p.add_argument("--id-range", nargs=2, type=int)
    p.add_argument(
        "--subset",
        choices=["all", "Core", "highquality"],
        default="all",
    )
    p.add_argument("--Core", action="store_true")
    p.add_argument("--device", default="npu:0")
    p.add_argument("--precision", default="fp32")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compile-mode", choices=["eager", "torchair"], default="eager")
    p.add_argument("--compile-dynamic", action="store_true")
    p.add_argument("--output-json", required=True)
    return  p


def main():
    args = creatparser().parse_args()
    subset = "Core" if args.Core and args.subset == "all" else args.subset
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("pleased check running device no fit ") from None
    md = pointDevice(args.device)
    precision = args.precision
    manual_seed(args.seed)

    results: dict[str, object] = {
        "device": str(check_useDevice(md)),
        "hardware": get_name(md),
        "precision": str(precision),
        "compile_mode": args.compile_mode,
        "compile_dynamic": bool(args.compile_dynamic),
        "subset": subset,
        "levels": {},
        "summary": {"total": 0, "ok": 0, "error": 0},
    }

    for n in args.levels:
        dataset = LocalXpuBenchDataset(
            level=n,
            task_ids=args.problem_ids,
            id_range=tuple(args.id_range) if args.id_range else None,
            Core=args.Core,
            subset=subset,
        )
        key = f"level{n}"
        results["levels"][key] = {}

        for problem in dataset:
            print(f"[audit] {key} {problem.name}")
            results["summary"]["total"] += 1
            prepared = None
            output = None
            try:
                prepared = Prepareproblem(
                    problem,
                    args.device,
                    args.precision,
                    args.seed,
                )
                prepared.model, compile_metadata = compileModel_mode(
                    prepared.model,
                    compile_mode=args.compile_mode,
                    dynamic=args.compile_dynamic,
                )
                output = run_taskAndoutput(prepared, seed=args.seed)
                e = {
                    "status": "ok",
                    "problem_id": problem.problem_id,
                    "path": str(problem.path),
                    **compile_metadata,
                    "output_summary": serilize_error(output),
                }
                results["summary"]["ok"] += 1
            except Exception as exc:
                e = {
                    "status": "error",
                    "problem_id": problem.problem_id,
                    "path": str(problem.path),
                    **errortodicT(exc),
                }
                results["summary"]["error"] += 1
            finally:
                output = None
                prepared = None
                release_runtime_memory(md)

            results["levels"][key][problem.name] = e
    print("output result")
    op = Path(args.output_json)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[saved] {op}")
    print("[summary]", json.dumps(results["summary"], ensure_ascii=False))
    return 0 if results["summary"]["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

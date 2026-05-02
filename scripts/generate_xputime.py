from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from xpubench.xpu_machine import (
    manual_seed,
    check_useDevice,
    get_name,
    release_runtime_memory,
    pointDevice,
    device_checkAvailable,
)
rt = Path(__file__).resolve().parents[1]
if str(rt) not in sys.path:
    sys.path.insert(0, str(rt))

from xpubench.run_mode import compileModel_mode

from xpubench.question_set import LocalXpuBenchDataset

from xpubench.compare import errortodicT

from xpubench.computeRuntime import time_mode_executor


from xpubench.runQustionS import Prepareproblem

import importlib

def getParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure NpuBench reference runtime on Ascend NPU.")
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--problem-ids", default=None)
    parser.add_argument("--id-range", nargs=2, type=int)
    parser.add_argument("--subset", choices=["all", "Core", "highquality"], default="all")
    parser.add_argument("--Xcar", default="npu:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--dicarhead", type=int, default=1)
    parser.add_argument("--method", choices=["npu_event", "host_time"], default="npu_event")
    parser.add_argument("--cmode", choices=["eager", "torchair"], default="eager")
    parser.add_argument("--compile-dynamic", action="store_true")
    parser.add_argument("--clear-cache", action="store_true")
    parser.add_argument("--restseed", action="store_true")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--json-out", dest="output_json")
    return parser


def parse_problem_ids(raw: str | None):
    if not raw:
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def main():
    args = getParser().parse_args()
    if not args.output_json:
        raise SystemExit("output-json is required")
    ids = parse_problem_ids(args.problem_ids)

    try:
        importlib.import_module("torch_npu")
    except Exception as e:
        raise RuntimeError(
            "run environment not fit"
        ) from e
    device = pointDevice(args.Xcar)

    results: dict[str, object] = {
        "metadata": {
            "levels": args.levels,
            "task_ids": ids,
            "id_range": args.id_range,
            "subset": args.subset,
            "device": str(check_useDevice(device)),
            "hardware": get_name(device) if device_checkAvailable() else None,
            "precision": args.precision,
            "seed": args.seed,
            "warmup": args.warmup,
            "trials": args.trials,
            "discard_first": args.dicarhead,
            "timing_method": args.method,
            "compile_mode": args.cmode,
            "compile_dynamic": args.compile_dynamic,
            "clear_cache": args.clear_cache,
            "reset_seed_each_trial": args.restseed,
        },
        "levels": {},
    }

    for n in args.levels:
        dataset = LocalXpuBenchDataset(
            level=n,
            task_ids=ids,
            Id_range=tuple(args.id_range) if args.id_range else None,
            subset=args.subset,
        )
        llkey = f"level{n}"
        results["levels"][llkey] = {}
        for T in dataset:
            print(f"[timing] {llkey} {T.name}")
            prepared = None
            try:
                prepared = Prepareproblem(
                    T,
                    device,
                    args.precision,
                    args.seed,
                )
                prepared.model.eval()

                prepared.model, compile_metadata = compileModel_mode(
                    prepared.model,
                    compile_mode=args.cmode,
                    dynamic=args.compile_dynamic,
                )
                _, stats = time_mode_executor(
                    prepared.model,
                    prepared.inputs,
                    device=str(check_useDevice(device)),
                    seedFN=manual_seed,
                    timing_method=args.method,
                    num_warmup=args.warmup,
                    num_trials=args.trials,
                    discard_first=args.dicarhead,
                    reset_seed=args.seed if args.restseed else None,
                    clear_device_memo=args.clear_cache,
                )

                results["levels"][llkey][T.name] = {
                    "status": "ok",
                    "problem_id": T.task_id,
                    "path": str(T.path),
                    **compile_metadata,
                    **stats,
                }
            except Exception as exc:
                results["levels"][llkey][T.name] = {
                    "status": "error",
                    "problem_id": T.task_id,
                    "path": str(T.path),
                    **errortodicT(exc),
                }
            finally:
                prepared = None
                release_runtime_memory(device)

    ph = Path(args.output_json)
    ph.parent.mkdir(parents=True, exist_ok=True)
    ph.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[saved] {ph}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

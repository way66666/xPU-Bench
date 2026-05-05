import argparse
import importlib
import json
import sys
from pathlib import Path
from xpubench.compare import evalAgainsttwocode

def get_Ars():
    psER = argparse.ArgumentParser(description="XPU TASK VS  ans to test . give result content or json file")
    psER.add_argument("--ref-origin", choices=["local", "xpubench"], required=True)
    psER.add_argument("--correct_num", type=int, default=1)
    psER.add_argument("--perf_num", type=int, default=3)
    psER.add_argument("--warmup", type=int, default=1)
    psER.add_argument("--ref-arch-src-path", default=None)
    psER.add_argument("--device", default="npu:0")
    psER.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    psER.add_argument("--level", type=int, default=None)
    psER.add_argument("--problem-id", type=int, default=None)
    psER.add_argument("--ans_path", default=None)
    psER.add_argument("--kernel-src-path", dest="candidate_path")
    psER.add_argument("--seed", type=int, default=42)
    psER.add_argument("--discard", type=int, default=0)
    psER.add_argument("--Method", choices=["npu_event", "host_time"], default="npu_event")
    psER.add_argument("--reference-compile-mode", choices=["eager", "torchair"], default="eager")
    psER.add_argument("--candidate-compile-mode", choices=["eager", "torchair"], default="eager")
    psER.add_argument("--reference-compile-dynamic", action="store_true")
    psER.add_argument("--candidate-compile-dynamic", action="store_true")
    psER.add_argument("--peform", action="store_true")
    psER.add_argument("--reset-seed-each-trial", action="store_true")
    psER.add_argument("--cacheClear", action="store_true")
    psER.add_argument("--extra-python-path", nargs="*", default=[])
    psER.add_argument("--preload-module", nargs="*", default=[])
    psER.add_argument("--a", type=float, default=1e-2)
    psER.add_argument("--R", type=float, default=1e-2)
    psER.add_argument(
        "--skip-auto-build",
        action="store_true",
        help="NO NEED build c++ code",
    )
    psER.add_argument(
        "--build-timeouttime",
        type=float,
        default=900.0,
        help="set a time to avoid longtime build.",
    )
    psER.add_argument(
        "--in-process",
        action="store_true",
        help="Run evaluation in the current process instead of an isolated subprocess.",
    )
    psER.add_argument(
        "--timeouttime",
        type=float,
        default=600.0,
        help="Timeout for the isolated evaluation runtime.",
    )
    psER.add_argument("--output-json", default=None)
    return psER
def vetify_correctandfast():
    A = get_Ars().parse_args()
    if not A.ans_path:
        raise SystemExit("--ans_path or --kernel-src-path is required")
    try:
        importlib.import_module("torch_npu")
    except Exception as exc:
        raise RuntimeError("device environmen error")
    res = evalAgainsttwocode(
        ro=A.ref_origin,
        rasp=A.ref_arch_src_path,
        level=A.level,
        problem_id=A.problem_id,
        candidate_path=A.ans_path,
        device=A.device,
        precision=A.precision,
        seed=A.seed,
        num_correct_trials=A.correct_num,
        num_perf_trials=A.perf_num,
        num_warmup=A.warmup,
        discard_first=A.discard,
        timing_method=A.Method,
        reference_compile_mode=A.reference_compile_mode,
        ansCompilemode=A.candidate_compile_mode,
        reference_compile_dynamic=A.reference_compile_dynamic,
        ans_dynamicompile=A.candidate_compile_dynamic,
        measure_performance=A.peform,
        reset_seed_each_trial=A.reset_seed_each_trial,
        clear_cache=A.cacheClear,
        atol=A.a,
        rtol=A.R,
        extra_python_paths=A.extra_python_path,
        preload_modules=A.preload_module,
        auto_build=not A.skip_auto_build,
        build_timeout_seconds=A.build_timeouttime,
        use_subprocess=not A.in_process,
        timeout_seconds=A.timeouttime,
    )
    values = {
        "compiled": res.compiled,
        "correctness": res.correctness,
        "metadata": res.metadata,
        "reference_runtime_stats": res.reference_runtime_stats,
        "candidate_runtime_stats": res.candidate_runtime_stats,
    }
    if A.output_json:
        oPATH = Path(A.output_json)
        oPATH.parent.mkdir(parents=True, exist_ok=True)
        oPATH.write_text(json.dumps(values, indent=2, ensure_ascii=False))
        print(f"res saving in  {oPATH}")
    print(json.dumps(values, indent=2, ensure_ascii=False))
    if res.compiled and res.correctness :
        return 0
    else:
        return 1
if __name__ == "__main__":
    vetify_correctandfast()

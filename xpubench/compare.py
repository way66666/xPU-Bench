from .run_mode import compileModel_mode
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
from .computeRuntime import time_mode_executor
from types import ModuleType
from typing import Any
import importlib
import importlib.util
import multiprocessing as mp
import sys
import traceback
import torch
import torch_npu 
from .question_set import LocalXpuBenchDataset
from .static_check_code import  check_candidate_source
from .xpu_machine import get_name, manual_seed, Tack_valuetodevice, check_useDevice, pointDevice
from .runQustionS import clone_num, Compute_allclose





def serilize_error(num: Any) :
    if isinstance(num, torch.Tensor):
        return {
            "shape": list(num.shape),
            "dtype": str(num.dtype),
            "device": str(num.device),
        }
    result=[]
    if isinstance(num, list):
        for n in num:
            result.append(serilize_error(n))
        return result
    if isinstance(num, tuple):
        for i in num:
            result.append(serilize_error(n))
        return tuple(result)
    if isinstance(num, dict):
        return {key: serilize_error(item) for key, item in num.items()}
    return type(num).__name__


def errortodicT(exc):
   return {
        "error_type": f"{exc.__class__.__module__}.{exc.__class__.__name__}",
        "error_message": str(exc),
    }



@dataclass
class answerEvalResult:
    compiled: bool
    correctness: bool
    metadata: dict[str, Any] = field(default_factory=dict)
    candidate_runtime_stats: dict[str, Any] = field(default_factory=dict)
    reference_runtime_stats: dict[str, Any] = field(default_factory=dict)


def loadTOresult(p):
    return answerEvalResult(
        bool(p.get("compiled", False)),
        bool(p.get("correctness", False)),
        dict(p.get("metadata", {})),
        dict(p.get("candidate_runtime_stats", {})),
        dict(p.get("reference_runtime_stats", {})),
    )
def res_toload(result) :
    return {
        "compiled": result.compiled,
        "correctness": result.correctness,
        "metadata": result.metadata,
        "candidate_runtime_stats": result.candidate_runtime_stats,
        "reference_runtime_stats": result.reference_runtime_stats,
    }

def load_path(path: str | Path, module_name: str):
    d = Path(path).resolve()
    pe = importlib.util.spec_from_file_location(module_name, d)
    if pe is None or pe.loader is None:
        raise RuntimeError(f"Unable to load python module from {d}")
    module = importlib.util.module_from_spec(pe)
    pe.loader.exec_module(module)
    return module


def reference_sov(
    ro: str,
    rasp: str | None = None,
    level: int | None = None,
    problem_id: int | None = None,
) :
    rolow = ro.lower()
    if rolow == "local":
        if not rasp:
            raise ValueError("rasp is required")
        pa = Path(rasp).resolve()
        return str(pa), load_path(pa, f"ref_{pa.stem}")

    if rolow in {"xpubench", "bench", "benchmark"}:
        if level is None or problem_id is None:
            raise ValueError("level && problem_id are required")
        ds = LocalXpuBenchDataset(level=level)
        p = ds.get_taskid(problem_id)
        return str(p.path), load_path(p.path, f"ref_level{level}_{problem_id}")

    raise ValueError(f"Unsupported ro: {ro}")


def opthook(module: ModuleType, hook_name: str, **kwargs):
    hook = getattr(module, hook_name, None)
    if not callable(hook):
        return None
    try:
        return hook(**kwargs)
    except TypeError:
        return hook()


def checkPypath(extra_python_paths: list[str] | None):
    m: list[str] = []
    for rw in extra_python_paths or []:
        resd = str(Path(rw).resolve())
        m.append(resd)
        if resd not in sys.path:
            sys.path.insert(0, resd)
    return m


def preload(module_names: list[str] | None) :
    loaded: list[str] = []
    for module_name in module_names or []:
        importlib.import_module(module_name)
        loaded.append(module_name)
    return loaded


def answermodel_lOAD(module: ModuleType):
    CLSM = getattr(module, "ModelNew", None)
    if CLSM is None:
        raise AttributeError(f"{module.__file__} BIXU HAVE ModelNew")
    return CLSM


def compressCOMMAND(output: str, limit: int = 500) -> str:
    if len(output) <= limit:
        return output
    remove = len(output) - limit
    return f"... [compress {remove} chars]\n{output[-limit:]}"


def _discover_candidate_artifacts(candidate_dir: Path, limit: int = 32) :
    artifacts: list[str] = []
    for pattern in ("*.whl", "*.so", "*.run"):
        for path in sorted(candidate_dir.rglob(pattern)):
            if any(part in {".git", "__pycache__"} for part in path.parts):
                continue
            artifacts.append(str(path))
            if len(artifacts) >= limit:
                return artifacts
    return artifacts


def runbuildcommand(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_seconds: float | None,
) :
    runed = subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    return {
        "command": command,
        "cwd": str(cwd),
        "returncode": runed.returncode,
        "stdout": compressCOMMAND(runed.stdout or ""),
        "stderr": compressCOMMAND(runed.stderr or ""),
    }


def _install_latestWheel(
    candidate_dir: Path,
    install_dir: Path,
    env: dict[str, str],
    timeout_seconds: float | None,
):
    ws = sorted((candidate_dir / "dist").glob("*.whl"), key=lambda item: item.stat().st_mtime, reverse=True)
    if not ws:
        return False, {"status": "misswheel", "wheel_dir": str(candidate_dir / "dist")}, []

    wpath = ws[0]
    if install_dir.exists():
        shutil.rmtree(install_dir)
    install_dir.mkdir(parents=True, exist_ok=True)

    loaded = runbuildcommand(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            "--target",
            str(install_dir),
            str(wpath),
        ],
        cwd=candidate_dir,
        env=env,
        timeout_seconds=timeout_seconds,
    )
    loaded["wheel_path"] = str(wpath)
    loaded["install_dir"] = str(install_dir)
    if loaded["returncode"] != 0:
        loaded["status"] = "install_failed"
        return False, loaded, []
    loaded["status"] = "installed"
    return True, loaded, [str(install_dir)]


def artifactsBuildans(
    candidate_path: str | Path,
    extra_python_paths: list[str] | None = None,
    auto_build: bool = True,
    build_timeout_seconds: float | None = 900.0,
) :
    timeout=None
    if   build_timeout_seconds and build_timeout_seconds>0:
        timeout=build_timeout_seconds

    ansdir = Path(candidate_path).resolve().parent
    ansroot = ansdir / ".npubench_build"
    install_dir = ansroot / "site-packages"
    cmakeDIR = ansroot / "cmake-build"
    inserted_paths = [str(ansdir)]
    metadata: dict[str, Any] = {
        "auto_build": auto_build,
        "candidate_dir": str(ansdir),
        "build_root": str(ansroot),
        "install_dir": str(install_dir),
        "cmake_build_dir": str(cmakeDIR),
        "build_timeout_seconds": timeout,
    }

    Env = os.environ.copy()
    py_paths = [str(ansdir), *[str(Path(path).resolve()) for path in extra_python_paths or []]]
    current_pythonpath = Env.get("PYTHONPATH")
    if current_pythonpath:
        py_paths.append(current_pythonpath)
    Env["PYTHONPATH"] = os.pathsep.join(py_paths)
    Env["NPUBENCH_CANDIDATE_DIR"] = str(ansdir)
    Env["NPUBENCH_BUILD_ROOT"] = str(ansroot)
    Env["NPUBENCH_INSTALL_DIR"] = str(install_dir)
    Env["NPUBENCH_CMAKE_BUILD_DIR"] = str(cmakeDIR)

    if not auto_build:
        metadata["status"] = "disabled"
        metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
        return True, metadata, inserted_paths

    buildScript = ansdir / "build.sh"
    setup_py = ansdir / "setup.py"
    pyproject_toml = ansdir / "pyproject.toml"
    CMAKElist = ansdir / "CMakeLists.txt"

    try:
        if buildScript.exists():
            metadata["method"] = "build.sh"
            metadata["build_entry"] = str(buildScript)
            build_payload = runbuildcommand(
                ["bash", str(buildScript)],
                cwd=ansdir,
                env=Env,
                timeout_seconds=timeout,
            )
            metadata["build"] = build_payload
            if build_payload["returncode"] != 0:
                metadata["status"] = "build_failed"
                metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                return False, metadata, inserted_paths

            if any((ansdir / "dist").glob("*.whl")):
                install_ok, install_payload, install_paths = _install_latestWheel(
                    ansdir,
                    install_dir,
                    Env,
                    timeout,
                )
                metadata["install"] = install_payload
                if not install_ok:
                    metadata["status"] = "install_failed"
                    metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                    return False, metadata, inserted_paths
                inserted_paths = install_paths + inserted_paths

            metadata["status"] = "built"
        elif setup_py.exists():
            metadata["method"] = "setup.py"
            metadata["build_entry"] = str(setup_py)
            build_payload = runbuildcommand(
                [sys.executable, "setup.py", "bdist_wheel"],
                cwd=ansdir,
                env=Env,
                timeout_seconds=timeout,
            )
            metadata["build"] = build_payload
            if build_payload["returncode"] != 0:
                metadata["status"] = "build_failed"
                metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                return False, metadata, inserted_paths

            install_ok, install_payload, install_paths = _install_latestWheel(
                ansdir,
                install_dir,
                Env,
                timeout,
            )
            metadata["install"] = install_payload
            if not install_ok:
                metadata["status"] = "install_failed"
                metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                return False, metadata, inserted_paths
            inserted_paths = install_paths + inserted_paths
            metadata["status"] = "built"
        elif pyproject_toml.exists():
            metadata["method"] = "pyproject"
            metadata["build_entry"] = str(pyproject_toml)
            if install_dir.exists():
                shutil.rmtree(install_dir)
            install_dir.mkdir(parents=True, exist_ok=True)
            install_payload = runbuildcommand(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--upgrade",
                    "--force-reinstall",
                    "--no-deps",
                    "--target",
                    str(install_dir),
                    str(ansdir),
                ],
                cwd=ansdir,
                env=Env,
                timeout_seconds=timeout,
            )
            metadata["install"] = install_payload
            if install_payload["returncode"] != 0:
                metadata["status"] = "install_failed"
                metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                return False, metadata, inserted_paths
            inserted_paths = [str(install_dir)] + inserted_paths
            metadata["status"] = "built"
        elif CMAKElist.exists():
            metadata["method"] = "cmake"
            metadata["build_entry"] = str(CMAKElist)
            if cmakeDIR.exists():
                shutil.rmtree(cmakeDIR)
            cmakeDIR.mkdir(parents=True, exist_ok=True)
            configure_payload = runbuildcommand(
                ["cmake", "-S", str(ansdir), "-B", str(cmakeDIR)],
                cwd=ansdir,
                env=Env,
                timeout_seconds=timeout,
            )
            metadata["cmake_configure"] = configure_payload
            if configure_payload["returncode"] != 0:
                metadata["status"] = "build_failed"
                metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                return False, metadata, inserted_paths
            build_payload = runbuildcommand(
                ["cmake", "--build", str(cmakeDIR), "-j"],
                cwd=ansdir,
                env=Env,
                timeout_seconds=timeout,
            )
            metadata["build"] = build_payload
            if build_payload["returncode"] != 0:
                metadata["status"] = "build_failed"
                metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
                return False, metadata, inserted_paths

            candidate_build_dir = ansdir / "build"
            for path in (cmakeDIR, candidate_build_dir, candidate_build_dir / "lib", cmakeDIR / "lib"):
                if path.exists():
                    inserted_paths.insert(0, str(path))
            metadata["status"] = "built"
        else:
            metadata["status"] = "skipped_no_build_entry"
    except subprocess.TimeoutExpired as exc:
        metadata["status"] = "build_timeout"
        metadata["error_type"] = type(exc).__name__
        metadata["error_message"] = str(exc)
        metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
        return False, metadata, inserted_paths
    except Exception as exc:
        metadata["status"] = "build_exception"
        metadata.update(errortodicT(exc))
        metadata["traceback"] = traceback.format_exc()
        metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
        return False, metadata, inserted_paths

    metadata["artifacts"] = _discover_candidate_artifacts(ansdir)
    return True, metadata, inserted_paths


def modelandinpus(
    ref_module: ModuleType,
    ansmodule: ModuleType,
    device: str | int | torch.device | None,
    precision: str | torch.dtype,
    seed: int,
    reference_compile_mode: str,
    ansCompilemode: str,
    reference_compile_dynamic: bool,
    ansdymicMODE: bool,
) :
    


    rdev = pointDevice(device)
    target_dtype=None
    if precision.lower()=="bf16":
        target_dtype=torch.bfloat16
    elif precision.lower()=="fp16":
        target_dtype=torch.float16
    else :
        target_dtype=torch.float32

    refCLS = getattr(ref_module, "Model", None)
    get_model_inputs = getattr(ref_module, "get_model_inputs", None)
    init_model = getattr(ref_module, "init_model", None)
    ansmodel_cls = answermodel_lOAD(ansmodule)

    if refCLS is None or get_model_inputs is None or init_model is None:
        raise AttributeError("Reference module Err code")

    opthook(
        ansmodule,
        "prepare_environment",
        device=rdev,
        precision=target_dtype,
        seed=seed,
        reference_compile_mode=reference_compile_mode,
        ansCompilemode=ansCompilemode,
    )
    opthook(
        ansmodule,
        "prepare",
        device=rdev,
        precision=target_dtype,
        seed=seed,
    )

    manual_seed(seed)
    ref_init_inputs = list(init_model())
    ref_init_inputs = Tack_valuetodevice(ref_init_inputs, rdev, target_dtype)

    candidate_init_inputs = opthook(
        ansmodule,
        "get_candidate_init_inputs",
        reference_init_inputs=clone_num(ref_init_inputs),
        device=rdev,
        precision=target_dtype,
        seed=seed,
    )
    if candidate_init_inputs is None:
        candidate_init_inputs = clone_num(ref_init_inputs)
    else:
        candidate_init_inputs = Tack_valuetodevice(candidate_init_inputs, rdev, target_dtype)

    manual_seed(seed)
    ref_model = refCLS(*ref_init_inputs)
    ref_model = Tack_valuetodevice(ref_model, rdev, target_dtype)

    manual_seed(seed)
    ansmodel = ansmodel_cls(*candidate_init_inputs)
    ansmodel = Tack_valuetodevice(ansmodel, rdev, target_dtype)

    manual_seed(seed)
    inputs = list(get_model_inputs())
    inputs = Tack_valuetodevice(inputs, rdev, target_dtype)

    ref_model, ref_compile_metadata = compileModel_mode(
        ref_model,
        compile_mode=reference_compile_mode,
        dynamic=reference_compile_dynamic,
    )
    ansmodel, candidate_compile_metadata = compileModel_mode(
        ansmodel,
        compile_mode=ansCompilemode,
        dynamic=ansdymicMODE,
    )

    return ref_model, ansmodel, inputs, {
        "reference_compile": ref_compile_metadata,
        "candidate_compile": candidate_compile_metadata,
    }


def _run_model(model: torch.nn.Module, inputs: list[Any], seed: int) :
    manual_seed(seed)
    with torch.no_grad():
        O = model(*clone_num(inputs))
        torch.npu.synchronize()
        return O


def EVAL_taskandans(
    ro: str,
    candidate_path: str,
    rasp: str | None = None,
    level: int | None = None,
    problem_id: int | None = None,
    device: str | int | torch.device | None = "npu:0",
    precision: str | torch.dtype = "fp32",
    seed: int = 42,
    num_correct_trials: int = 5,
    num_perf_trials: int = 20,
    num_warmup: int = 5,
    discard_first: int = 1,
    timing_method: str = "npu_event",
    reference_compile_mode: str = "eager",
    ansCompilemode: str = "eager",
    reference_compile_dynamic: bool = False,
    ans_dynamicompile: bool = False,
    measure_performance: bool = True,
    reset_seed_each_trial: bool = True,
    clear_cache: bool = False,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    extra_python_paths: list[str] | None = None,
    preload_modules: list[str] | None = None,
    auto_build: bool = True,
    build_timeout_seconds: float | None = 900.0,
) :
    build_ok, build_metadata, build_paths = artifactsBuildans(
        candidate_path=candidate_path,
        extra_python_paths=extra_python_paths,
        auto_build=auto_build,
        build_timeout_seconds=build_timeout_seconds,
    )
    inserted_paths = checkPypath([*build_paths, *(extra_python_paths or [])])
    loaded_modules = preload(preload_modules)
    ref_path, ref_module = reference_sov(
        ro,
        rasp,
        level,
        problem_id,
    )
    ansmodule = load_path(candidate_path, f"npubench_candidate_{Path(candidate_path).stem}")
    
    resolved_device = pointDevice(device)
    metadata: dict[str, Any] = {
        "reference_path": ref_path,
        "candidate_path": str(Path(candidate_path).resolve()),
        "device": str(check_useDevice(resolved_device)),
        "hardware": get_name(resolved_device),
        "precision": str(precision),
        "reference_compile_mode": reference_compile_mode,
        "ansCompilemode": ansCompilemode,
        "reference_compile_dynamic": reference_compile_dynamic,
        "ans_dynamicompile": ans_dynamicompile,
        "auto_build": auto_build,
        "build_timeout_seconds": build_timeout_seconds,
        "candidate_build": build_metadata,
        "extra_python_paths": inserted_paths,
        "preload_modules": loaded_modules,
        "num_warmup": num_warmup,
        "discard_first": discard_first,
        "reset_seed_each_trial": reset_seed_each_trial,
        "clear_cache": clear_cache,
    }

    if not build_ok:
        metadata["error_type"] = "CandidateBuildError"
        metadata["error_message"] = "Candidate build/install failed before runtime evaluation."
        return answerEvalResult(compiled=False, correctness=False, metadata=metadata)
    try:
        ref_model, ansmodel, inputs, compile_metadata = modelandinpus(
            ansmodule=ansmodule,
            ref_module=ref_module,
            device=resolved_device,
            precision=precision,
            seed=seed,
            reference_compile_mode=reference_compile_mode,
            ansCompilemode=ansCompilemode,
            reference_compile_dynamic=reference_compile_dynamic,
            ansdymicMODE=ans_dynamicompile,
        )
        
        metadata.update(compile_metadata)
    except Exception as exc:
        metadata.update(errortodicT(exc))
        metadata["traceback"] = traceback.format_exc()
        opthook(ansmodule, "cleanup")
        return answerEvalResult(compiled=False, correctness=False, metadata=metadata)

    try:
        for trial in range(num_correct_trials):
            trial_seed = seed + trial
            manual_seed(trial_seed)
            get_model_inputs = getattr(ref_module, "get_model_inputs")
            
            if precision.lower()=="bf16":
                type=torch.bfloat16
            elif precision.lower()=="fp16":
                type=torch.float16
            else :
                type=torch.float32

            trial_inputs = Tack_valuetodevice(list(get_model_inputs()), resolved_device, type)

            ref_output = _run_model(ref_model, trial_inputs, trial_seed)
            candidate_output = _run_model(ansmodel, trial_inputs, trial_seed)

            if not Compute_allclose(ref_output, candidate_output, atol, rtol):
                metadata["correctness_trial"] = trial
                metadata["correctness_status"] = "mismatch"
                metadata["reference_output"] = serilize_error(ref_output)
                metadata["candidate_output"] = serilize_error(candidate_output)
                opthook(ansmodule, "cleanup")
                return answerEvalResult(compiled=True, correctness=False, metadata=metadata)
    except Exception as exc:
        metadata.update(errortodicT(exc))
        metadata["traceback"] = traceback.format_exc()
        opthook(ansmodule, "cleanup")
        return answerEvalResult(compiled=True, correctness=False, metadata=metadata)

    result = answerEvalResult(compiled=True, correctness=True, metadata=metadata)

    if measure_performance:
        try:
            reference_elapsed, reference_stats = time_mode_executor(
                ref_model,
                inputs,
                device=str(check_useDevice(resolved_device)),
                seedFN=manual_seed,
                timing_method=timing_method,
                num_warmup=num_warmup,
                num_trials=num_perf_trials,
                discard_first=discard_first,
                reset_seed=seed if reset_seed_each_trial else None,
                clear_device_memo=clear_cache,
            )


            candidate_elapsed, candidate_stats = time_mode_executor(
                ansmodel,
                inputs,
                device=str(check_useDevice(resolved_device)),
                seedFN=manual_seed,
                timing_method=timing_method,
                num_warmup=num_warmup,
                num_trials=num_perf_trials,
                discard_first=discard_first,
                reset_seed=seed if reset_seed_each_trial else None,
                clear_device_memo=clear_cache,
            )
            result.reference_runtime_stats = reference_stats
            result.candidate_runtime_stats = candidate_stats
            result.metadata["reference_elapsed_ms"] = reference_elapsed
            result.metadata["candidate_elapsed_ms"] = candidate_elapsed
            if candidate_stats.get("mean_ms"):
                result.metadata["speedup_vs_reference"] = (
                    reference_stats["mean_ms"] / candidate_stats["mean_ms"]
                )
        except Exception as exc:
            result.metadata["performance_error"] = errortodicT(exc)
            result.metadata["performance_traceback"] = traceback.format_exc()

    opthook(ansmodule, "cleanup")
    return result


def _subprocess_worker(result_queue: Any, kwargs: dict[str, Any]):
    try:
        result = EVAL_taskandans(**kwargs)
        payload = res_toload(result)
    except BaseException as exc:  
        payload = res_toload(
            answerEvalResult(
                compiled=False,
                correctness=False,
                metadata={
                    **errortodicT(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        )
    result_queue.put(payload)


def evalAgainsttwocode(
    ro: str,
    candidate_path: str,
    rasp: str | None = None,
    level: int | None = None,
    problem_id: int | None = None,
    device: str | int | torch.device | None = "npu:0",
    precision: str | torch.dtype = "fp32",
    seed: int = 42,
    num_correct_trials: int = 5,
    num_perf_trials: int = 20,
    num_warmup: int = 5,
    discard_first: int = 1,
    timing_method: str = "npu_event",
    reference_compile_mode: str = "eager",
    ansCompilemode: str = "eager",
    reference_compile_dynamic: bool = False,
    ans_dynamicompile: bool = False,
    measure_performance: bool = True,
    reset_seed_each_trial: bool = True,
    clear_cache: bool = False,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    extra_python_paths: list[str] | None = None,
    preload_modules: list[str] | None = None,
    use_subprocess: bool = True,
    timeout_seconds: float | None = 600.0,
    auto_build: bool = True,
    build_timeout_seconds: float | None = 900.0,
    run_static_checks: bool = True,
    fail_on_static_warning: bool = False,
) :
    static_payload: dict[str, Any] | None = None
    static_status: str | None = None
    if run_static_checks:
        static_check = check_candidate_source(candidate_path)
        static_payload = static_check.to_dict()
        static_status = static_check.status
        if static_status == "error" or (fail_on_static_warning and static_status == "warning"):
            return answerEvalResult(
                compiled=False,
                correctness=False,
                metadata={
                    "reference_path": str(Path(rasp).resolve()) if rasp else None,
                    "candidate_path": str(Path(candidate_path).resolve()),
                    "ro": ro,
                    "level": level,
                    "problem_id": problem_id,
                    "device": str(device),
                    "static_check": static_payload,
                    "static_check_status": static_status,
                    "static_check_blocked": True,
                    "error_type": "StaticCheckError",
                    "error_message": (
                        "Candidate was blocked static anti-cheat checker before runtime evaluation."
                    ),
                },
            )
    kwargs = {
        "ro": ro,
        "candidate_path": candidate_path,
        "rasp": rasp,
        "level": level,
        "problem_id": problem_id,
        "device": device,
        "precision": precision,
        "seed": seed,
        "num_correct_trials": num_correct_trials,
        "num_perf_trials": num_perf_trials,
        "num_warmup": num_warmup,
        "discard_first": discard_first,
        "timing_method": timing_method,
        "reference_compile_mode": reference_compile_mode,
        "ansCompilemode": ansCompilemode,
        "reference_compile_dynamic": reference_compile_dynamic,
        "ans_dynamicompile": ans_dynamicompile,
        "measure_performance": measure_performance,
        "reset_seed_each_trial": reset_seed_each_trial,
        "clear_cache": clear_cache,
        "atol": atol,
        "rtol": rtol,
        "extra_python_paths": extra_python_paths,
        "preload_modules": preload_modules,
        "auto_build": auto_build,
        "build_timeout_seconds": build_timeout_seconds,
    }

    timeOUT = None if timeout_seconds is None or timeout_seconds <= 0 else timeout_seconds
    if not use_subprocess:
        R = EVAL_taskandans(**kwargs)
        if run_static_checks:
            R.metadata.setdefault("static_check", static_payload)
            R.metadata.setdefault("static_check_status", static_status)
        R.metadata.setdefault("isolated_subprocess", False)
        R.metadata.setdefault("timeout_seconds", timeOUT)
        return R

    ctx = mp.get_context("spawn")
    RQ = ctx.Queue(maxsize=1)
    P = ctx.Process(target=_subprocess_worker, args=(RQ, kwargs))
    P.start()
    P.join(timeOUT)

    if P.is_alive():
        P.terminate()
        P.join(5)
        return answerEvalResult(
            compiled=False,
            correctness=False,
            metadata={
                "reference_path": str(Path(rasp).resolve()) if rasp else None,
                "candidate_path": str(Path(candidate_path).resolve()),
                "ro": ro,
                "level": level,
                "problem_id": problem_id,
                "device": str(device),
                "isolated_subprocess": True,
                "timeout_seconds": timeOUT,
                "error_type": "builtins.TimeoutError",
                "error_message": f"Candidate evaluation exceeded timeout 。seconds in isolated subprocess.",
            },
        )

    payload: dict[str, Any] | None = None
    if not RQ.empty():
        payload = RQ.get()
    RQ.close()
    RQ.join_thread()

    if payload is None:
        return answerEvalResult(
            compiled=False,
            correctness=False,
            metadata={
                "reference_path": str(Path(rasp).resolve()) if rasp else None,
                "candidate_path": str(Path(candidate_path).resolve()),
                "ro": ro,
                "level": level,
                "problem_id": problem_id,
                "device": str(device),
                "isolated_subprocess": True,
                "timeout_seconds": timeOUT,
                "error_type": "subprocess.ExitError",
                "error_message": (
                    "Ans evaluation subprocess exited nohave returning a result. "
                    f"exitcode={P.exitcode}"
                ),
                "subprocess_exitcode": P.exitcode,
            },
        )

    res = loadTOresult(payload)
    if run_static_checks:
        res.metadata.setdefault("static_check", static_payload)
        res.metadata.setdefault("static_check_status", static_status)
    res.metadata.setdefault("isolated_subprocess", True)
    res.metadata.setdefault("timeout_seconds", timeOUT)
    res.metadata.setdefault("subprocess_exitcode", P.exitcode)
    return res



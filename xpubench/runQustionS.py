from dataclasses import dataclass
from typing import Any
from .question_set import q_Task, Load_module
from .xpu_machine import manual_seed, Tack_valuetodevice, check_useDevice, pointDevice, synchronize
import torch  as t
import torch_npu  as tn


@dataclass
class readyProblem:
    problem: q_Task
    module: Any
    model: t.nn.Module
    inputs: list[Any]
    initmodel: list[Any]
    device: t.device
    machineCompute_precision: t.dtype


def Prepareproblem(
    problem: q_Task,
    device: str | int | t.device | None = None,
    machineCompute_precision: str | t.dtype = "fp32",
    random_seed: int = 42,
) :
    resolved_device = pointDevice(device)
    dtype=None
    if machineCompute_precision.lower() =="fp32":
        dtype=t.float32
    elif machineCompute_precision.lower()=="fp16":
        dtype=t.float16
    elif machineCompute_precision.lower()=="bf16":
        dtype=t.bfloat16
    elif machineCompute_precision.lower() =="bfloat16":
        dtype=t.bfloat16
    else:
        print("No this machineCompute_precision")
        raise ValueError("machineCompute_precision Error")
    precision_type = dtype
    if isinstance(machineCompute_precision, t.dtype):
        print("use :"+machineCompute_precision)

    module = Load_module(problem)

    model_Object = getattr(module, "Model", None)
    get_model_inputs = getattr(module, "get_model_inputs", None)
    init_model = getattr(module, "init_model", None)
    if model_Object is None or get_model_inputs is None or init_model is None:
        raise AttributeError(
            f"{problem.path} must have Model, get_model_inputs init_model."
        )

    manual_seed(random_seed)
    initmodel = list(init_model())
    initmodel = Tack_valuetodevice(initmodel, resolved_device, precision_type)
    manual_seed(random_seed)
    inputs = list(get_model_inputs())
    inputs = Tack_valuetodevice(inputs, resolved_device, precision_type)
    manual_seed(random_seed)
    model = model_Object(*initmodel)
    model = Tack_valuetodevice(model, resolved_device, precision_type)

    return readyProblem(
        problem=problem,
        module=module,
        model=model,
        inputs=inputs,
        initmodel=initmodel,
        device=check_useDevice(resolved_device),
        machineCompute_precision=precision_type,
    )


def clone_num(num: Any) :
    if isinstance(num, t.Tensor):
        return num.clone()
    if isinstance(num, list):
        return [clone_num(n) for n in num]
    if isinstance(num, tuple):
        return tuple(clone_num(n) for n in num)
    if isinstance(num, dict):
        return {key: clone_num(n) for key, n in num.items()}
    return num


def run_taskAndoutput(prepared: readyProblem, seed: int | None = None):
    if seed is not None:
        manual_seed(seed)
    with t.no_grad():
        o = prepared.model(*clone_num(prepared.inputs))
        synchronize(prepared.device)
        return o


def Compute_allclose(
    i: Any,
    k: Any,
    absT: float = 1e-3,
    Relative: float = 1e-3,
) :
    lengi=len(i)
    lenk=len(k)
    if isinstance(i, list) and isinstance(k, list):

        f= True if lengi==lenk else False
        return f and all(
            Compute_allclose(l_item, r_item, absT=absT, Relative=Relative)
            for l_item, r_item in zip(i, k)
        )
    if isinstance(i, t.Tensor) and isinstance(k, t.Tensor):
        if i.shape != k.shape:
            return False
        return t.allclose(i, k, atol=absT, rtol=Relative, equal_nan=True)


    if isinstance(i, dict) and isinstance(k, dict):
        if set(i) != set(k):
            return False
        return all(
            Compute_allclose(i[key], k[key], absT=absT, Relative=Relative)
            for key in i
        )
    if isinstance(i, tuple) and isinstance(k, tuple):
        return lengi == lenk and all(
            Compute_allclose(l_item, r_item, absT=absT, Relative=Relative)
            for l_item, r_item in zip(i, k)
        )

    return i == k

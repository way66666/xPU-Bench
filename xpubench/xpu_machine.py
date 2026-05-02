import gc
import importlib
import torch
import torch_npu 
import numpy as np



Usedevice = None

def manual_seed(seed):
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    if hasattr(torch.npu, "manual_seed_all"):
        torch.npu.manual_seed_all(seed)

def get_name(device=None):
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("check your files and machine version")

    rd= check_useDevice(device)
    return str(torch.npu.get_device_name(rd))

def check_useDevice(device=None):
    if device is None:
        import os
        device = os.environ.get("NPU_BENCH_DEVICE", "npu:0")

    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, int):
        resolved = torch.device(f"npu:{device}")
    else:
        resolved = torch.device(str(device))

    if resolved.type != "npu":
        raise ValueError(f"run task need npu device")
    return resolved


def Tack_valuetodevice(value, device=None, dtype=None):
    resolved = check_useDevice(device)
    target_dtype=None
    if dtype is not None :
        if isinstance(dtype, torch.dtype):
            target_dtype = dtype
        else:
            lower_dtype=dtype.lower()
            if lower_dtype == "fp32":
                target_dtype=torch.float32
            elif lower_dtype =="fp16":
                target_dtype=torch.float16
            elif  lower_dtype=="bf16":
                target_dtype=torch.bfloat16
            else:
                raise ValueError(f"Unsupported precision")
    if isinstance(value, torch.nn.Module):
        if target_dtype is None:
            return value.to(device=resolved)
        return value.to(device=resolved, dtype=target_dtype)

    if isinstance(value, torch.Tensor):
        if target_dtype is not None and value.is_floating_point():
            return value.to(device=resolved, dtype=target_dtype)
        return value.to(device=resolved)

    if isinstance(value, list):
        return [Tack_valuetodevice(item, resolved, target_dtype) for item in value]
    if isinstance(value, tuple):
        return tuple(Tack_valuetodevice(item, resolved, target_dtype) for item in value)
    if isinstance(value, dict):
        return {key: Tack_valuetodevice(item, resolved, target_dtype) for key, item in value.items()}
    return value


def synchronize(device=None):
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")

    torch.npu.synchronize(check_useDevice(device))


def emptyCache():
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")

    torch.npu.empty_cache()



def release_runtime_memory(D=None, tackGarbag=True, clear_cache=True, clear_m=True):
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")

    clean_E = None
    if D is not None:
        try:
            synchronize(D)
        except Exception as exc:
            clean_E = exc
    if tackGarbag:
        gc.collect()
    if clear_cache:
        try:
            emptyCache()
        except Exception as exc:
            if clean_E is None:
                clean_E = exc
    if clean_E is not None and not clear_m:
        raise clean_E



def device_checkAvailable():
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")

    return bool(torch.npu.is_available())



def pointDevice(d=None):
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ")

    R = check_useDevice(d)

    global Usedevice
    D_str = str(R)
    if Usedevice is not None and Usedevice != D_str:
        raise RuntimeError("can't switch device process please started new")

    torch.npu.set_device(R)
    Usedevice = D_str
    return R




def create_Timing(usetiming=True):
    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")

    return torch.npu.Event(enable_timing=usetiming)


def resetPeamemory(device=None):

    if not hasattr(torch, "npu"):
        raise RuntimeError("need torch.npu ,check your files and machine version")

    try:
        importlib.import_module("torch_npu")
    except Exception:
        raise RuntimeError("need torch_npu") from None

    resolved = check_useDevice(device)
    if hasattr(torch.npu, "reset_peak_memory_stats"):
        torch.npu.reset_peak_memory_stats(resolved)


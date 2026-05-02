import math
import time
from typing import Any
from .xpu_machine import create_Timing, get_name, emptyCache, resetPeamemory, synchronize
from .runQustionS import clone_num

def Percentile_result(num: list[float], percen: float):
    if not num:
        return float("nan")
    if len(num) == 1:
        return num[0]
    r = percen * (len(num) - 1)
    lower_r = math.floor(r)
    upper_r = math.ceil(r)
    if lower_r == upper_r:
        return num[lower_r]
    weight = r - lower_r
    return num[lower_r] * (1.0 - weight) + num[upper_r] * weight


def getTimeresult(elapsed_ms: list[float], hardware: str | None = None):
    if not elapsed_ms:
        raise ValueError("elapsed_ms is empty ")

    OS = sorted(elapsed_ms)
    ms = sum(elapsed_ms) / len(elapsed_ms)
    variance = sum((item - ms) ** 2 for item in elapsed_ms) / len(elapsed_ms)
    median = Percentile_result(OS, 0.5)
    return {
        "num_trials": len(elapsed_ms),
        "mean_ms": ms,
        "median_ms": median,
        "min_ms": OS[0],
        "max_ms": OS[-1],
        "p90_ms": Percentile_result(OS, 0.9),
        "std_ms": math.sqrt(variance),
        "hardware": hardware or "",
    }


def timing_useNpu(
    model: Any,
    inputs: list[Any],
    warm_ROUND: int,
    num_trials: int,
    discardFirstresult: int,
    device: str,
    reset_seed: int | None,
    seed_fn: Any,
    clear_cache: bool,
):
    for i in range(warm_ROUND):
        if reset_seed is not None:
            seed_fn(reset_seed)
        model(*clone_num(inputs))
        synchronize(device)

    if clear_cache:
        print("qingchu huancun ")
        emptyCache()
        resetPeamemory(device)

    elapsed_ms: list[float] = []
    for i in range(num_trials + discardFirstresult):
        synchronize(device)
        if reset_seed is not None:
            seed_fn(reset_seed)

        start = create_Timing(enable_timing=True)
        End = create_Timing(enable_timing=True)
        start.record()
        model(*clone_num(inputs))
        End.record()
        synchronize(device)

        if i >= discardFirstresult:
            elapsed_ms.append(start.elapsed_time(End))
    return elapsed_ms



def timing_usehost(
    model: Any,
    inputs: list[Any],
    num_warmup: int,
    num_trials: int,
    dicard: int,
    device: str,
    new_seed: int | None,
    seedFN: Any,
    clear_device_memo: bool,
):
    for _ in range(num_warmup):
        if new_seed is not None:
            seedFN(new_seed)
        model(*clone_num(inputs))
        synchronize(device)

    if clear_device_memo:
        emptyCache()
        resetPeamemory(device)

    elapsed_ms: list[float] = []
    for trial in range(num_trials + dicard):
        synchronize(device)
        if new_seed is not None:
            seedFN(new_seed)
        start = time.perf_counter()
        model(*clone_num(inputs))
        synchronize(device)
        end = time.perf_counter()
        if trial >= dicard:
            elapsed_ms.append((end - start) * 1000.0)
    return elapsed_ms


def time_mode_executor(
    model: Any,
    inputs: list[Any],
    device: str,
    seedFN: Any,
    timing_method: str = "npu_event",
    num_warmup: int = 5,
    num_trials: int = 50,
    discard_first: int = 1,
    reset_seed: int | None = None,
    clear_device_memo: bool = False,
):
    normalized = timing_method.lower()
    if normalized == "npu_event":
        elapsed_ms = timing_useNpu(
            model,
            inputs,
            num_warmup,
            num_trials,
            discard_first,
            device,
            reset_seed,
            seedFN,
            clear_device_memo,
        )
    elif normalized == "host_time":
        elapsed_ms = timing_usehost(
            model,
            inputs,
            num_warmup,
            num_trials,
            discard_first,
            device,
            reset_seed,
            seedFN,
            clear_device_memo,
        )
    else:
        raise ValueError(f" error parameter timemode")

    R = getTimeresult(elapsed_ms, hardware=get_name(device))
    return elapsed_ms, R

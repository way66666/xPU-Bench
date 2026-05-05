from __future__ import annotations
import torch as t
import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path



def strTotorch(name: str):
    totrans = {
        "fp16": t.float16,
        "fp32": t.float32,
        "bf16": t.bfloat16,
    }
    return totrans[name]


def vetify_argstor() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify xpubench custom-op example is importable and callable.")
    parser.add_argument("--package-name", default="packname")
    parser.add_argument("--op-namespace", default="xpu")
    parser.add_argument("--op-name", default="definenew_kernel")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dtype", choices=["fp16", "fp32", "bf16"], default="fp16")
    parser.add_argument("--shape", nargs="+", type=int, default=[8, 2048])
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--extra-python-path", nargs="*", default=[])
    parser.add_argument("--output-json", default=None)
    return parser



def ROP(namespace: str, name: str):
    ns = getattr(t.ops, namespace, None)
    if ns is None:
        return None
    return getattr(ns, name, None)


def vetify():
    Astor = vetify_argstor().parse_args()
    for extra_path in reversed(Astor.extra_python_path):
        if extra_path and extra_path not in sys.path:
            sys.path.insert(0, extra_path)

    res: dict[str, object] = {
        "package_name": Astor.package_name,
        "op_namespace": Astor.op_namespace,
        "op_name": Astor.op_name,
        "device": Astor.device,
        "dtype": Astor.dtype,
        "shape": Astor.shape,
        "imported": False,
        "op_available": False,
        "correctness": False,
    }
    try:
        importlib.import_module(Astor.package_name)
        res["imported"] = True
        op = ROP(Astor.op_namespace, Astor.op_name)
        res["op_available"] = op is not None
        if op is None:
            raise RuntimeError(f"t.ops.{Astor.op_namespace}.{Astor.op_name} is not available")

        dtype = strTotorch(Astor.dtype)
        x = t.randn(*Astor.shape, device=Astor.device, dtype=dtype)
        y = t.randn(*Astor.shape, device=Astor.device, dtype=dtype)
        out = op(x, y)
        expected = t.add(x, y)
        correctness = bool(t.allclose(out.cpu(), expected.cpu(), atol=Astor.atol, rtol=Astor.rtol))
        res["correctness"] = correctness
        res["output_shape"] = list(out.shape)
        res["output_dtype"] = str(out.dtype)
        if not correctness:
            raise RuntimeError("define kernel op output mismatch")
    except Exception as exc: 
        res["error_type"] = type(exc).__name__
        res["error_message"] = str(exc)
        res["traceback"] = traceback.format_exc()

    text = json.dumps(res, indent=2, ensure_ascii=False)
    print(text)

    if Astor.output_json:
        output_path = Path(Astor.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")

    return 0 if res.get("imported") and res.get("op_available") and res.get("correctness") else 1


if __name__ == "__main__":
    vetify()

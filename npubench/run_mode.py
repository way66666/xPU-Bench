import importlib
from collections.abc import Callable
import torch
import torch_npu 

def torch_Airmode() :
    importlib.import_module("torch_npu")
    all_Error: list[Exception] = []
    try:
        cmo = importlib.import_module("torchair.configs.compiler_config")
        back_can = importlib.import_module("torchair.npu_fx_compiler")
        return cmo.CompilerConfig, back_can.get_npu_backend
    except Exception as e:
        print("enviroment error retry")
        all_Error.append(e)
    try:
        torchair = importlib.import_module("torchair")
        return torchair.CompilerConfig, torchair.get_npu_backend
    except Exception as er:
        print("torchair error")
        all_Error.append(er)
    raise RuntimeError(
        "compile_mode='torchair' need a work  TorchAir ."
    ) from all_Error[-1]


def compileModel_mode(
    M: torch.nn.Module,
    compile_mode: str = "eager",
    dynamic: bool = False,
) :
    modeTolow = compile_mode.lower()
    if modeTolow == "eager":
        return M, {"compile_mode": "eager", "dynamic": False}
    elif modeTolow != "torchair":
        if modeTolow=="compile":
            print("no support compile mode")
        raise ValueError(f"Unsupported compile mode: {compile_mode}")
    
    cofingcompile, backcann = torch_Airmode()
    compiler_config = cofingcompile()
    npu_backend = backcann(compiler_config=compiler_config)
    compiled_model = torch.compile(M, backend=npu_backend, dynamic=dynamic)
    return compiled_model, {"compile_mode": "torchair", "dynamic": dynamic}

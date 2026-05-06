import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import streamlit as st
from config import EVAL_OUTPUT_ROOT, ROOT
from data import FolderAns
from state import checkloginstate


def vetifycustomcode(
    *,
    package_name: str,
    op_namespace: str,
    op_name: str,
    device: str,
    dtype: str,
    shape: list[int],
    extra_python_path: str,
) :
    EVAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output_path = EVAL_OUTPUT_ROOT / f"custom_op_check_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    cmd = [
        sys.executable,
        "scripts/verifyDefineKernel.py",
        "--package-name",
        package_name,
        "--op-namespace",
        op_namespace,
        "--op-name",
        op_name,
        "--device",
        device,
        "--dtype",
        dtype,
        "--shape",
        *[str(item) for item in shape],
        "--output-json",
        str(output_path),
    ]
    extra_python_path = extra_python_path.strip()
    if extra_python_path:
        cmd.extend(["--extra-python-path", extra_python_path])
    print(cmd)
    result = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    return result.returncode, result.stdout, result.stderr, output_path


def _load_values(output_path, stdout) -> dict[str, object] | None:
    if output_path.exists():
        return json.loads(output_path.read_text(encoding="utf-8"))
    l = stdout.find("{")
    if l >= 0:
        return json.loads(stdout[l:])
    return None


def _returnResult(returncode: int, stdout: str, stderr: str, output_path: Path) :
    values = _load_values(output_path, stdout)
    if values is None:
        st.error("没有解析到 custom op 检测结果。")
        st.code(stdout or stderr, language="text")
        return

    imported = bool(values.get("imported"))
    op_available = bool(values.get("op_available"))
    called = bool(values.get("called"))
    output_ok = bool(values.get("output_ok"))
    if returncode == 0 and imported and op_available and called and output_ok:
        st.success("自定义算子检测通过")
    else:
        st.error("自定义算子检测未通过")
    a, b, c, d = st.columns(4)
    a.metric("导入", "通过" if imported else "失败")
    b.metric("注册", "通过" if op_available else "失败")
    c.metric("调用", "通过" if called else "失败")
    d.metric("输出", "正常" if output_ok else "异常")
    d.metric("结果文件", str(output_path.relative_to(ROOT)))
    st.code(json.dumps(values, indent=2, ensure_ascii=False), language="json")
    if stderr.strip():
        with st.expander("stderr"):
            st.code(stderr, language="text")


def render() :
    if not checkloginstate():
        return

    st.title("自定义算子使用检测")
    st.caption("填写相关信息可验证 自定义算子编译后是否可导入、注册并且用于设备调用。")
    folders = FolderAns()
    folder_options = [""] + folders
    selected_folder = st.selectbox("候选工程目录", folder_options)
    col_a, col_b = st.columns(2)
    with col_a:
        package_name = st.text_input("包名", value="packetname")
    with col_b:
        op_namespace = st.text_input("算子命名空间", value="npu")

    col_c, col_d = st.columns(2)
    with col_c:
        op_name = st.text_input("算子名", value="kernelname")
    with col_d:
        device = st.text_input("设备", value="npu:0")

    col_e, col_f = st.columns(2)
    with col_e:
        dtype = st.selectbox("输入精度", ["fp32", "fp16", "bf16"], index=0)
    with col_f:
        shape_text = st.text_input("Shape", value="512,512", help="逗号分隔，例如 512,512")
    selec=ROOT / selected_folder 
    pypath=selec / package_name.strip()

    matches = sorted(
        path
        for path in selec.rglob(package_name)
        if path.is_dir() and (path / "__init__.py").exists()
    )
    if matches:
        pypath=str(matches[0].parent)
    if st.button("开始检测", type="primary", use_container_width=True):
        try:
            shape = [int(item.strip()) for item in shape_text.split(",") if item.strip()]
            if not shape:
                raise ValueError("shape 不能为空")
            result = vetifycustomcode(
                package_name=package_name.strip(),
                op_namespace=op_namespace.strip(),
                op_name=op_name.strip(),
                device=device.strip(),
                dtype=dtype,
                shape=shape,
                extra_python_path=pypath
            )
        except Exception as exc:
            st.error(f"检测启动失败：{exc}")
            return
        _returnResult(*result)

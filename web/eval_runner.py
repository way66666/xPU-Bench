import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import streamlit as STREAM
from web.config import EVAL_OUTPUT_ROOT, ROOT
from web.data import candidate_labels, taskSelector


OLDARTIFACT = {"build", ".npubench_build", "dist", "__pycache__"}


def clearoldpacket(p):
    candidate_dir = p.resolve().parent
    clearlist =[]

    for dirname in OLDARTIFACT:
        t = candidate_dir / dirname
        if t.exists():
            shutil.rmtree(t)
            clearlist.append(str(t.relative_to(ROOT)))

    for pattern in ("*.egg-info",):
        for t in candidate_dir.glob(pattern):
            if t.is_dir():
                shutil.rmtree(t)
                clearlist.append(str(t.relative_to(ROOT)))

    return clearlist
def eval_common_controls(prefix):
    level, tid = taskSelector(prefix)
    labels = candidate_labels()
    if not labels:
        STREAM.info("没有上传文件无法进行测试。")
        return None
    ans = STREAM.selectbox("自定义model_new.py", labels, key=f"{prefix}_candidate")
    col_a, col_b, col_c, col_d = STREAM.columns(4)
    with col_a:
        device = STREAM.text_input("设备", value="npu:0", key=f"{prefix}_device")
    with col_b:
        precision = STREAM.selectbox("精度", ["fp32", "fp16", "bf16"], key=f"{prefix}_precision")
    with col_c:
        seed = STREAM.number_input("随机种子", min_value=0, value=42, step=1, key=f"{prefix}_seed")
    with col_d:
        timeout = STREAM.number_input("超时秒数", min_value=30, value=600, step=30, key=f"{prefix}_timeout")
    
    return {
        "level": level,
        "problem_id": tid,
        "candidate": ans,
        "device": device,
        "precision": precision,
        "seed": int(seed),
        "timeout": int(timeout),
        "extra_python_path": str((ROOT / ans).parent),
    }


def runCom(
    config: dict[str, object],
    *,
    measure_performance: bool,
    num_correct: int,
    num_perf: int,
    warmup: int,
) :
    EVAL_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    mode = "speed" if measure_performance else "correctness"
    output_path = EVAL_OUTPUT_ROOT / (
        f"{mode}_level{config['level']}_{config['problem_id']}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
    )
    p = ROOT / str(config["candidate"])

    removed_artifacts = clearoldpacket(p)
    print(removed_artifacts)

    cmd = [
        sys.executable,
        "scripts/test_envirAndans.py",
        "--ref-origin",
        "xpubench",
        "--level",
        str(config["level"]),
        "--problem-id",
        str(config["problem_id"]),
        "--ans_path",
        str(ROOT / str(config["candidate"])),
        "--device",
        str(config["device"]),
        "--precision",
        str(config["precision"]),
        "--seed",
        str(config["seed"]),
        "--correct_num",
        str(num_correct),
        "--perf_num",
        str(num_perf),
        "--warmup",
        str(warmup),
        "--timeouttime",
        str(config["timeout"]),
        "--output-json",
        str(output_path),
    ]

    if measure_performance:
        cmd.append("--peform")

  
    com = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, timeout=int(config["timeout"]) + 30)
  
    return com.returncode, com.stdout, com.stderr, output_path


def getvalues(output_path: Path, stdout: str):
    if output_path.exists():
        return json.loads(output_path.read_text(encoding="utf-8"))
    start = stdout.find("{")
    if start >= 0:
        return json.loads(stdout[start:])
    return None

def runtime_mean_ms(stats):
    if not isinstance(stats, dict):
        return None
    for n in ("mean_ms", "mean", "avg_ms", "median_ms"):
        value = stats.get(n)
        if isinstance(value, (int, float)):
            return float(value)
    return None
def render_eval_result(returncode: int, stdout: str, stderr: str, output_path: Path, *, show_speed: bool):
    values = getvalues(output_path, stdout)
    if values is None:
        STREAM.error("没有解析到评测 JSON。")
        STREAM.code(stdout or stderr, language="text")
        return

    compiled = bool(values.get("compiled"))
    correctness = bool(values.get("correctness"))
    if returncode == 0 and compiled and correctness:
        STREAM.success("评测通过")
    else:
        STREAM.error("评测未通过")

    col_a, col_b, col_c = STREAM.columns(3)
    col_a.metric("编译", "通过" if compiled else "失败")
    col_b.metric("正确性", "通过" if correctness else "失败")
    col_c.metric("结果文件", str(output_path.relative_to(ROOT)))

    if show_speed:
        data = values.get("metadata", {})
        reference_ms = runtime_mean_ms(values.get("reference_runtime_stats"))
        candidate_ms = runtime_mean_ms(values.get("candidate_runtime_stats"))
        baseline_ms = runtime_mean_ms(values.get("baseline_eager_runtime_stats"))
        mcs = STREAM.columns(3)
        mcs[0].metric("Reference ms", f"{reference_ms:.4f}" if reference_ms is not None else "N/A")
        mcs[1].metric("Candidate ms", f"{candidate_ms:.4f}" if candidate_ms is not None else "N/A")
        if candidate_ms and reference_ms:
            speedup = reference_ms / candidate_ms
            mcs[2].metric("相对 Reference", f"{speedup:.2f}x")
        else:
            mcs[2].metric("Baseline ms", f"{baseline_ms:.4f}" if baseline_ms is not None else "N/A")

        if isinstance(data, dict):
            if data.get("performance_error"):
                STREAM.error("性能计时阶段报错，请检查选项是否填入正确。")
                STREAM.json(data["performance_error"])
            for key in ("baseline_eager_performance_error", "baseline_torchair_performance_error"):
                if data.get(key):
                    STREAM.warning(f"{key}，该 baseline 结果不会用于最终速度对比。")
                    STREAM.json(data[key])

    STREAM.code(json.dumps(values, indent=2, ensure_ascii=False), language="json")
    if stderr.strip():
        with STREAM.expander("stderr"):
            STREAM.code(stderr, language="text")

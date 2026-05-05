from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from .question_set import PROBLEM_PATH, LocalXpuBenchDataset


R = Path(__file__).resolve().parents[1]
T_rootp = R / "tip"
EXAM_RP = R / "examples"
bench_root = R / "benchmarks_torch_npu"


@dataclass(frozen=True)
class TaskbuiRes:
    level: int
    problem_id: int
    problem_name: str
    problem_path: str
    variant: str
    tip_option: str
    template_path: str
    eval_command: str
    tip_text: str

def baseskele():
    return """
你需要导入相关运行的依赖类似torch相关的的跟机器的依赖，指定第一张卡
进而需要导入自定义的算子包并使用到前向运行的时候
并且需要定义一个叫做ModelNew的方法作为入口
自定义算子需要提供相关的build.sh跟setup.py等文件从而通过编译。并且CMakeLists.txt也必不可少必须存在。算子通常需要host跟kernel的c语言编写文件。若可以提供加载编译后的包文件更好。
""".strip()

def tip_load(variant: str) :
    return variant, T_rootp / "tip.md"


def check_tiptype(tip_option: str):
    typetip = tip_option.lower().replace("-", "_")
    valid = {"onlytask", "givetip",}
    if typetip not in valid:
        raise ValueError(
            "no support this types"
        )
    return typetip



def Ptip():
    return [
        (
            "new自定义算子 project",
            [
                EXAM_RP / "new_tipgoodP",
                bench_root / "level1" / "1_MatrixCompute_.py",
                EXAM_RP / "new_tipgoodP" / "model_new.py",
                EXAM_RP / "new_tipgoodP" / "build.sh",
                EXAM_RP / "new_tipgoodP" / "setup.py",
                EXAM_RP / "new_tipgoodP" / "CMakeLists.txt",
            ],
        ),
    ]


def _examples_block(tip_option: str):
    if tip_option !="givetip":
        return ""
    Ss = [
        "## tip Project",
        "",
        "提供tip project to refer",
    ]
    for title, paths in Ptip():
        Ss.append("")
        Ss.append(f"### {title}")
        for p in paths:
            Ss.append(f"- `{p.relative_to(R)}`")
    return "\n".join(Ss)


def try_process_tip(tip_option: str):
    if tip_option not in {"givetip", "tip"}:
        return ""

    return """

注意事项：
实现xpu算子优化前可先通过task查看其中的任务代码。包含着model的代码分析相关存在优化的内容。
确定当前服务器芯片型号以及相关acl层的路径并且通过相关命令确认soc跟info
必须保持新实现代码的内容输入样式以及输出样式保持一致。
同时精度以及返回结果都与原来一致否则正确性直接判负。
不能单纯提交C代码而不存在相关编译文件否则编译错误直接判负错误。
另外自定义的算子不能调用官方库否则规范性错误判不通过。
当运行后会输出相关结果可以供或许修改代码再次提交。
参考样例:
若存在参考文件可以提供模仿学习。
在参考样例中存在相关的代码格式提交所需文件可参考。
同时提交文件命名最好规范学习样例文件。
""".strip()

def testcom(level: int, problem_id: int):
    lines = [
        "NPUBENCH_SOC_VERSION=<actual_chip_from_npu_smi_info> python3 scripts/run_and_check_npu.py \\",
        "  --ref-origin npubench \\",
        f"  --level {level} \\",
        f"  --problem-id {problem_id} \\",
        "  --candidate-path /path/to/model_new_npu.py \\",
        "  --device npu:0 \\",
        "  --precision fp32 \\",
        "  --extra-python-path /path/to/custom_op_project \\",
        "  --measure-performance \\",
        "  --timeout-seconds 600 \\",
        f"  --output-json results/run_and_check_level{level}_{problem_id}.json",
    ]
    return "\n".join(lines)





def get_tasktip(
    level: int,
    problem_id: int,
    variant: str = "custom-op",
    tip_option: str = "givetip",
    base_path: str | Path = PROBLEM_PATH,
) -> TaskbuiRes:
    nv, tp = tip_load(variant)
    chose = check_tiptype(tip_option)
    dset = LocalXpuBenchDataset(level, base_path,[problem_id])
    t = dset.get_taskid(problem_id)

    tip_Temp = tp.read_text()
    eval_command = testcom(level=level, problem_id=problem_id)
    R = tip_Temp.format(
        level=level,
        problem_id=problem_id,
        problem_name=t.name,
        problem_path=str(t.path),
        tip_mustknown_block=try_process_tip(chose),
        examples_block=_examples_block(chose),
        task_code=t.code_content.rstrip(),
        input_tip=baseskele(),
        eval_command=eval_command,
    )

    return TaskbuiRes(
        level=level,
        problem_id=problem_id,
        problem_name=t.name,
        problem_path=str(t.path),
        variant=nv,
        tip_option=chose,
        template_path=tp,
        eval_command=eval_command,
        tip_text=R,
    )


__all__ = [
    "TaskbuiRes",
    "get_tasktip",
    "T_rootp",
    "EXAM_RP",
    "bench_root",
]

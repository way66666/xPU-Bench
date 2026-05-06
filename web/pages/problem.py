from pathlib import Path
import streamlit as st
from xpubench.question_set import PROBLEM_PATH
from xpubench.task_descri import get_tasktip
from web.config import DESCRIBE_TYPE, TASK_OUTPUT_ROOT, ROOT
from web.data import loadtaskOpt
from web.state import checkloginstate


def givetask() :
    if not checkloginstate():
        return
    st.title("任务获取")
    st.caption("请根据下列描述完成相关要求完成代码编写")

    ac, bc, cc = st.columns([1, 2, 3])
    with ac:
        level = st.selectbox("Level", [1, 2, 3], index=0)
    ops = loadtaskOpt(level)
    task = [f"{tid}: {name}" for tid, name in ops]
    with bc:
        selected = st.selectbox("题目", task)
    with cc:
        tiptype = st.selectbox("tip类型", DESCRIBE_TYPE, index=0)
    problem_id = int(selected.split(":", 1)[0])
    if st.button("生成任务相关要求", type="primary", use_container_width=True):
        taskdescribe = get_tasktip(
            level=level,
            problem_id=problem_id,
            tip_option=tiptype,
            base_path=PROBLEM_PATH,
        )
        TASK_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        Opath = TASK_OUTPUT_ROOT / f"level{level}_{problem_id}_{tiptype}.md"
        Opath.write_text(taskdescribe.tip_text, encoding="utf-8")

        st.success(f"已生成：{Opath.relative_to(ROOT)}")
        left, right = st.columns([1, 1])
        left.markdown(f"**题目文件**  \n`{Path(taskdescribe.problem_path).relative_to(ROOT)}`")
        right.markdown("**自测命令**")
        right.code(taskdescribe.eval_command, language="bash")
        st.download_button(
            "下载任务要求",
            data=taskdescribe.tip_text,
            file_name=Opath.name,
            mime="text/markdown",
            use_container_width=True,
        )
        st.text_area("TASK内容", value=taskdescribe.tip_text, height=388)



import streamlit as st

from web.eval_runner import eval_common_controls, render_eval_result, runCom
from web.state import checkloginstate


def render_correctness():
    if not checkloginstate():
        return

    st.title("正确性测试")
    st.caption("静态检测后，将对自定义工程文件进行 correctness 检查。")
    correct = eval_common_controls("correctness")
    if correct is None:
        return
    g, l = st.columns(2)
    with g:
        num_correct = st.number_input("正确性轮数", min_value=1, value=3, step=1)
    with l:
        warmup = st.number_input("Warmup", min_value=0, value=0, step=1, key="correctness_warmup")

    if st.button("开始正确性测试", type="primary", use_container_width=True):
        with st.spinner("正在运行正确性测试..."):
            try:
                result = runCom(
                    correct,
                    measure_performance=False,
                    num_correct=int(num_correct),
                    num_perf=0,
                    warmup=int(warmup),
                )
            except Exception as exc:
                st.error(f"测试启动失败：{exc}")
                return
        render_eval_result(*result, show_speed=False)

def render_speed():
    if not checkloginstate():
        return
    st.title("速度对比")
    st.caption("在 correctness 通过的基础上，计算速度。")
    fast = eval_common_controls("speed")
    if fast is None:
        return
    columnz, columnx, columnc = st.columns(3)
    with columnz:
        num_correct = st.number_input("正确性轮数", min_value=1, value=1, step=1, key="speed_correct")
    with columnx:
        num_perf = st.number_input("性能轮数", min_value=1, value=20, step=1)
    with columnc:
        warmup = st.number_input("Warmup", min_value=0, value=5, step=1, key="speed_warmup")
    if st.button("开始速度对比", type="primary", use_container_width=True):
        with st.spinner("正在运行速度对比..."):
            try:
                result = runCom(
                    fast,
                    measure_performance=True,
                    num_correct=int(num_correct),
                    num_perf=int(num_perf),
                    warmup=int(warmup),
                )
            except Exception as e:
                st.error(f"测试启动失败 请查看代码是否出错")
                return
        render_eval_result(*result, show_speed=True)


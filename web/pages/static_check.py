import json
import shutil
from datetime import datetime
from pathlib import Path
from time import timezone
import streamlit as st
from xpubench.static_check_code import check_candidate_source
from web.config import ROOT, UPLOAD_ROOT
from web.data import (
    FolderAns,
    candidate_labels,
    check_candidate_folder,
    clearStr,
    extract_zip,
)
from web.state import checkloginstate


def getstaticcheckResult(path) :
    try:
        result = check_candidate_source(path)
    except Exception as e:
        st.error(f"静态检测失败：{e}")
        return

    status = result.status
    if status == "pass":
        st.success("静态检测通过测试")
    elif status == "warning":
        st.warning("静态检测存在警告信息")
    else:
        st.error("静态检测发现错误")

    i, j, k = st.columns(3)
    i.metric("状态", status)
    j.metric("错误", result.summary.get("error", 0))
    k.metric("警告", result.summary.get("warning", 0))

    res = result.to_dict()
    values = res.get("findings", [])
    if values:
        st.dataframe(values, use_container_width=True, hide_index=True)
    else:
        st.info("未发现静态风险。")
    st.code(json.dumps(res, indent=2, ensure_ascii=False), language="json")


def getFolderResult(folder: Path):
    if not folder.exists() or not folder.is_dir():
        st.error(f"文件夹不存在：{folder}")
        return
    pl = check_candidate_folder(folder)
    status = str(pl["status"])
    summary = pl["summary"]
    if status == "pass":
        st.success("文件夹静态检测通过")
    elif status == "warning":
        st.warning("文件夹静态检测存在警告")
    else:
        st.error("文件夹静态检测发现错误")

    n, m, e, f = st.columns(4)
    n.metric("状态", status)
    m.metric("model_new.py", summary["model_new_files"])
    e.metric("错误", summary["error"])
    f.metric("警告", summary["warning"])

    rows = []
    result = pl["result"]
    result_path = Path(str(result["candidate_path"]))
    try:
        display_path = str(result_path.relative_to(ROOT))
    except ValueError:
        display_path = str(result_path)
    st.dataframe(
        [
            {
                "候选入口": display_path,
                "状态": result["status"],
                "错误": result["summary"].get("error", 0),
                "警告": result["summary"].get("warning", 0),
            }
        ],
        use_container_width=True,
        hide_index=True,
    )
    for finding in result.get("findings", []):
        rows.append({"文件": display_path, **finding})

    if rows:
        st.subheader("问题清单")
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("未发现静态风险。")
    st.code(json.dumps(pl, indent=2, ensure_ascii=False), language="json")


def render() :
    if not checkloginstate():
        return

    st.title("静态检测")
    st.caption("请选择已经上传的自定义算子功能文件静态检测是否存在风险。")

    fold, tab_upload, onyfile = st.tabs(["检测候选文件夹", "上传并检测文件夹", "单文件检测"])
    with fold:
        folders = FolderAns()
        if not folders:
            st.info("没有找到可检测的候选文件夹。")
        else:
            selected = st.selectbox("选择候选文件夹", folders)
            selected_path = ROOT / selected
            if st.button("运行文件夹静态检测", type="primary", use_container_width=True):
                getFolderResult(selected_path)

    with tab_upload:
        upload_name = st.text_input(
            "检测提交名称",
            value=f"static_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        uploaded = st.file_uploader("上传候选工程 zip", type=["zip"], key="static_folder_upload")
        if uploaded and st.button("保存并检测文件夹", type="primary", use_container_width=True):
            target_dir = UPLOAD_ROOT / clearStr(upload_name)
            if target_dir.exists():
                shutil.rmtree(target_dir)
            try:
                saved = extract_zip(uploaded, target_dir)
            except Exception as e:
                st.error(f"上传过程中出现错误请重试：{e}")
                return
            st.session_state.last_uploaded_path = str(saved)
            getFolderResult(saved)

    with onyfile:
        labels = candidate_labels()
        if not labels:
            st.info("没有找到可检测的候选文件。")
            return

        selected = st.selectbox("选择候选文件", labels)
        selected_path = ROOT / selected
        if st.button("运行静态检测", type="primary", use_container_width=True):
            getstaticcheckResult(selected_path)


from datetime import datetime
import streamlit as S
from web.config import ROOT, UPLOAD_ROOT
from web.data import clearStr, extract_zip, list_upload_rows, replace_upload_target, uploadfileTO_write
from web.state import checkloginstate


def uploadcode():
    if not checkloginstate():
        return

    S.title("上传完成文件夹")
    S.caption("请上传已完成的自定义算子工程文件可使用zip压缩上传。")

    upload_name = S.text_input("提交名称", value=f"candidate_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}")
    uploaded = S.file_uploader("上传zip或者python", type=["zip", "py"])

    if uploaded and S.button("保存内容至本地", type="primary", use_container_width=True):
        name = clearStr(upload_name)
        dir = UPLOAD_ROOT / name
        replace_upload_target(dir)
        try:
            if uploaded.name.lower().endswith(".zip"):
                saved = extract_zip(uploaded, dir)
            else:
                saved = uploadfileTO_write(uploaded, dir / "model_new.py")
        except Exception as e:
            S.error(f"上传失败：{e}")
            return
        S.session_state.last_uploaded_path = str(saved)
        S.success(f"已保存到：{saved.relative_to(ROOT)}")

    rs = list_upload_rows()
    if rs:
        S.subheader("已上传内容")
        S.dataframe(rs, use_container_width=True, hide_index=True)
    else:
        S.info("暂时无上传内容，请你上传内容才可下一步。")


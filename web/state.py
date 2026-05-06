import streamlit as S
from web.config import listOption,IconPath


def ensure_state() :
    S.session_state.setdefault("authenticated", False)
    S.session_state.setdefault("username", "")
    S.session_state.setdefault("last_uploaded_path", "")
    S.session_state.setdefault("page", "登录")
def checkloginstate():
    if S.session_state.authenticated:
        return True
    S.info("登陆后才可以使用自定义算子评测平台（XPU Bench")
    return False


def navRender():
    islogin = bool(S.session_state.authenticated)
    avallabelPages = ("登录",) if not islogin else tuple(page for page in listOption if page != "登录")
    if S.session_state.page not in avallabelPages:
        S.session_state.page = avallabelPages[0]
    img,Lh, R = S.columns([2,2, 1])
    with img:
        S.markdown(" ")
        S.image(IconPath,width=70)
    with Lh:
        S.markdown(" ")
        S.markdown("          XpuBench")
        S.caption("性能测试平台")

    with R:
        if islogin:
            S.markdown(" ")
            S.caption(f"用户名称：{S.session_state.username}")
            if S.button("登出", use_container_width=True):
                S.session_state.authenticated = False
                S.session_state.username = ""
                S.session_state.page = "登录"
                S.rerun()

    dindex = avallabelPages.index(S.session_state.page)
    p = S.radio(
        "页面导航",
        avallabelPages,
        index=dindex,
        horizontal=True,
        label_visibility="collapsed",
    )
    S.session_state.page = p
    return p

import streamlit as st
def loginfuc() :
    st.title("登录")
    st.caption("请先通过登录方可解锁全部功能。")

    with st.form("login_form"):
        uname = st.text_input("用户名", value=st.session_state.username or "admin")
        pw = st.text_input("密码", type="password", value="")
        push = st.form_submit_button("登录", use_container_width=True)

    if push:
        if uname.strip() and (pw == "xpubench" or pw == "admin"):
            st.session_state.authenticated = True
            st.session_state.username = uname.strip()
            st.session_state.page = "获取相关题目"
            st.success("登录成功")
            st.rerun()
        else:
            st.error("用户名称不可以为空默认用户名admin")


import sys
from pathlib import Path
from web.pages import custom_op_check, eval_pages, login, problem, static_check, upload
from web.state import ensure_state, navRender
from web.theme import useThemetoPage, set_webPage
def pageinputor():
    set_webPage()
    ensure_state()
    P = navRender()
    useThemetoPage(P)
    if P == "登录":
        login.loginfuc()
    elif P == "获取相关题目":
        print("givestack")
        problem.givetask()
    elif P == "上传完成文件夹":
        upload.uploadcode()
    elif P == "静态检测":
        static_check.render()
    elif P == "自定义算子检测":
        custom_op_check.render()
    elif P == "正确性测试":
        eval_pages.render_correctness()
    elif P == "速度对比":
        eval_pages.render_speed()

if __name__ == "__main__":
    pageinputor()

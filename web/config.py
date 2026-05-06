from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPLOAD_ROOT = ROOT / "candidates" / "uploads"
TASK_OUTPUT_ROOT = ROOT / "results" / "tasktip"
EVAL_OUTPUT_ROOT = ROOT / "results" / "evalresult"
IconPath= ROOT/ "web" / "icon.jpg"

listOption = ("登录", "获取相关题目", "上传完成文件夹", "静态检测", "自定义算子检测", "正确性测试", "速度对比")
DESCRIBE_TYPE = ("onlytask", "givetip")
BACKCOLAR = {
    "网页登陆": "#14429f",
    "获取相关题目": "#ea9cd0",
    "上传完成文件夹": "#def368",
    "静态检测代码": "#f0e244",
    "自定义算子检测": "#64d6eb",
    "正确性测试": "#C16616",
    "速度对比": "#4577f6",
}

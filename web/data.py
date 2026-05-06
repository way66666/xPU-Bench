from config import ROOT, UPLOAD_ROOT
import shutil
import zipfile
from pathlib import Path
import streamlit as s
import sys
print(sys.path)  # 看看第一个路径是不是项目根目录
from xpubench.question_set import PROBLEM_PATH, LocalXpuBenchDataset
from xpubench.static_check_code import check_candidate_source



def extract_zip(uploaded_file, target_dir):
    path = target_dir.with_suffix(".zip")
    uploadfileTO_write(uploaded_file, path)
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as AR:
        for member in AR.infolist():
            member_path = (target_dir / member.filename).resolve()
            if not str(member_path).startswith(str(target_dir.resolve())):
                raise ValueError(f"zip progress raise error")
        AR.extractall(target_dir)
    return target_dir


def find_file(base: Path):
    if not base.exists():
        return []
    files = []
    for p in base.rglob("*.py"):
        if "__pycache__" in p.parts or p.name.startswith("."):
            continue
        files.append(p)
    return sorted(files)



def FolderAns() :
    rs = [ROOT / "candidates"]
    if s.session_state.last_uploaded_path:
        rs.insert(0, Path(s.session_state.last_uploaded_path))
    files = {}
    for root in rs:
        if not root.exists():
            continue
        if root.is_dir() and find_file(root):
            files[root.resolve()] = root
        for item in root.rglob("*"):
            if item.is_dir() and "__pycache__" not in item.parts and find_file(item):
                files[item.resolve()] = item
    return [str(path.relative_to(ROOT)) for path in sorted(files.values())]


def find_model_new_files(folder: Path):
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(path for path in folder.rglob("model_new.py") if "__pycache__" not in path.parts)


def getModelnewForfolder(folder: Path):
    fs = find_model_new_files(folder)
    if not fs:
        return None
    direct = folder / "model_new.py"
    if direct in fs:
        return direct
    return fs[0]


@s.cache_data(show_spinner=False)
def loadtaskOpt(level):
    dataset = LocalXpuBenchDataset(level=level, base_Path=PROBLEM_PATH)
    return [(t.task_id, t.name) for t in dataset]


def taskSelector(key_prefix: str):
    a, b = s.columns([1, 3])
    with a:
        level = s.selectbox("Level", [1, 2, 3], index=0, key=f"{key_prefix}_level")
    ops = loadtaskOpt(level)
    labels = [f"{tid}: {name}" for tid, name in ops]
    with b:
        selected = s.selectbox("题目", labels, key=f"{key_prefix}_problem")
    return level, int(selected.split(":", 1)[0])


def list_upload_rows():
    rs= []
    if not UPLOAD_ROOT.exists():
        return rs
    for n in sorted(UPLOAD_ROOT.iterdir()):
        rs.append(
            {
                "名称": n.name,
                "类型": "文件夹" if n.is_dir() else "文件",
                "路径": str(n.relative_to(ROOT)),
                "Python的文件数": len(find_file(n)) if n.is_dir() else int(n.suffix == ".py"),
            }
        )
    return rs


def replace_upload_target(target_dir: Path):
    if target_dir.exists():
        shutil.rmtree(target_dir)


def check_candidate_folder(folder: Path):
    Mnew_files = find_model_new_files(folder)
    mnp = getModelnewForfolder(folder)
    if mnp is None:
        return {
            "folder_path": str(folder),
            "candidate_path": None,
            "status": "error",
            "summary": {"model_new_files": 0, "error": 1, "warning": 0},
            "result": {
                "candidate_path": str(folder),
                "status": "error",
                "summary": {"error": 1, "warning": 0},
                "findings": [
                    {
                        "severity": "error",
                        "code": "missing_model_new_file",
                        "message": "Candidate folder must contain model_new.py.",
                        "line": None,
                        "col": None,
                    }
                ],
            },
        }

    try:
        res = check_candidate_source(mnp)
        values = res.to_dict()
    except Exception as exc:
        values = {
            "candidate_path": str(mnp),
            "status": "error",
            "summary": {"error": 1, "warning": 0},
            "findings": [
                {
                    "severity": "error",
                    "code": "static_check_exception",
                    "message": str(exc),
                    "line": None,
                    "col": None,
                }
            ],
        }

    S = values.get("summary", {})
    return {
        "folder_path": str(folder),
        "candidate_path": str(mnp),
        "status": values.get("status", "error"),
        "summary": {
            "model_new_files": len(Mnew_files),
            "error": int(S.get("error", 0)),
            "warning": int(S.get("warning", 0)),
        },
        "result": values,
    }



def candidate_labels():
    rs = [ROOT / "candidates"]
    if s.session_state.last_uploaded_path:
        rs.insert(0, Path(s.session_state.last_uploaded_path))
    candidates: list[Path] = []
    for r in rs:
        candidates.extend(find_file(r))
    unique_candidates = sorted({path.resolve(): path for path in candidates}.values())
    return [str(path.relative_to(ROOT)) for path in unique_candidates]



def clearStr(N):
    safe = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in  N.strip())
    return safe.strip("._") or "candidate"


def uploadfileTO_write(uploaded_file, P: Path):
    P.parent.mkdir(parents=True, exist_ok=True)
    with P.open("wb") as handle:
        handle.write(uploaded_file.getbuffer())
    return P

import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xpubench.static_check_code import check_candidate_source


def paser() :
    ser = argparse.ArgumentParser(description="anti-cheat checker to coding static.")
    ser.add_argument("--candidate-path", required=True, help="give modelnew python.")
    ser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Return a non-zero statu when coing right.",
    )
    ser.add_argument("--output-json", default=None, help="Optional JSON output path.")
    return ser


def main():
    A = paser().parse_args()
    res = check_candidate_source(A.candidate_path)
    P = res.to_dict()
    if A.output_json:
        op = Path(A.output_json).resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(P, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if res.status == "error":
        print("have error")
        return 1
    if A.fail_on_warning and res.status == "warning":
        print("WARIN")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

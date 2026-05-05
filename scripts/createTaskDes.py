import argparse
import sys
from pathlib import Path
from xpubench.task_descri import get_tasktip


def paser_creat():
    P = argparse.ArgumentParser(description="give task description and choose give tip or no.")
    P.add_argument("--level", type=int, required=True)
    P.add_argument("--problem-id", type=int, required=True)
    P.add_argument(
        "--tip-option",
        choices=["onlytask", "givetip", "tip"],
        default="givetip",
        help="choose give tip or onlytask .",
    )
    P.add_argument("--base-path", default=None)
    P.add_argument("--output-file", default=None)
    return P


def main():
    As = paser_creat().parse_args()
    ROOT = Path(__file__).resolve().parents[1]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    result = get_tasktip(
        level=As.level,
        problem_id=As.problem_id,
        tip_option=As.tip_option,
        base_path=As.base_path or (ROOT / "benchmarks_torch_npu"),
    )


    if As.output_file:
        output_path = Path(As.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.tip_text)
        print(f"save in  {output_path}")
    else:
        print(result.tip_text)
    return 0


if __name__ == "__main__":
    main()

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

oder = {"pass": 0, "warning": 1, "error": 2}

Banimport = {
    "http.client",
    "httpx",
    "multiprocessing",
    "requests",
    "socket",
    "subprocess",
    "urllib",
    "urllib.request",
}

RISKrot = {
    "os.system",
    "os.popen",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
    "subprocess.run",
}

RISKCALL = {
    "eval",
    "exec",
}

suspicionname = {
    "open",
}

supiciousAttr = {
    "read_bytes",
    "read_text",
    "write_bytes",
    "write_text",
}

CPU_AS = {
    "cpu",
    "item",
    "numpy",
    "tolist",
}

supiciousRefer = (
    "KernelBench",
    "NpuBench",
    "benchmarks",
    "benchmarks_torch_npu",
    "results",
)

mroot = {
    "time",
    "torch",
}

prefixpatch = (
    "torch.npu",
    "torch.nn.functional",
)

MODELNEW_NAME = "ModelNew"


@dataclass
class check_static:
    sever: str
    CODING: str
    M: str
    l: int | None = None
    col: int | None = None

    def to_dict(self):
        return {
            "severity": self.sever,
            "code": self.CODING,
            "message": self.M,
            "line": self.l,
            "col": self.col,
        }


@dataclass
class check_Result:
    candidate_path: str
    status: str
    findings: list[check_static] = field(default_factory=list)
    summary: dict[str, int] = field(default_factory=dict)

    def to_dict(self) :
        return {
            "candidate_path": self.candidate_path,
            "status": self.status,
            "summary": self.summary,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def chainAttribute(node: ast.AST):
    ps: list[str] = []
    now: ast.AST | None = node
    while isinstance(now, ast.Attribute):
        ps.append(now.attr)
        now = now.value
    if isinstance(now, ast.Name):
        ps.append(now.id)
        return ".".join(reversed(ps))
    return None


def _literal_string(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


class locate_Newmodel(ast.NodeVisitor):
    def __init__(self) :
        self.model_class: ast.ClassDef | None = None

    def visit_ClassDef(self, node: ast.ClassDef):
        if node.name == MODELNEW_NAME and self.model_class is None:
            self.model_class = node
        self.generic_visit(node)


class CHECKER_STATIC(ast.NodeVisitor):
    def __init__(self, P: Path):
        self.source_path = P
        self.findings: list[check_static] = []
        self.HAVEforward = False

    def add_finding(self, severity: str, code: str, message: str, node: ast.AST | None = None) :
        self.findings.append(
            check_static(
                severity=severity,
                code=code,
                message=message,
                line=getattr(node, "lineno", None),
                col=getattr(node, "col_offset", None),
            )
        )

    def visit_Import(self, node: ast.Import) :
        for alias in node.names:
            imported = alias.name
            if imported in Banimport:
                self.add_finding("error", "disallowed_import", f"detector importunallow : {imported}", node)
            if any(token.lower() in imported.lower() for token in ("bench", "benchmarks", "results")):
                self.add_finding(
                    "warning",
                    "suspicisionimport",
                    f"Import have candidate to benchmark internals: {imported}",
                    node,
                )
        self.generic_visit(node)

    def visitimportFrom(self, node: ast.ImportFrom):
        module = node.module or ""
        if module in Banimport:
            self.add_finding("error", "disallowed_import", f" import unfair : {module}", node)
        if any(token.lower() in module.lower() for token in ("bench", "benchmarks", "results")):
            self.add_finding(
                "warning",
                "suspicisionimport",
                f"Import have candidate to benchmark internals: {module}",
                node,
            )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) :
        if node.name == MODELNEW_NAME:
            self.HAVEforward = any(
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "forward" for stmt in node.body
            )
        self.generic_visit(node)

    def visitassign(self, node: ast.Assign) :
        for t in node.targets:
            CH = chainAttribute(t)
            if CH  and self.mokeytarger(CH ):
                self.add_finding(
                    "error",
                    "monkey_patch_assignment",
                    f"Assignment to protected runtime symbol not allowed:",
                    node,
                )
        self.generic_visit(node)

    def visitannassign(self, node: ast.AnnAssign):
        c = chainAttribute(node.target)

        if c and self.mokeytarger(c):
            self.add_finding(
                "error",
                "monkey_patch_assignment",
                f"Assignment to protected runtime  have not allowed symbol",
                node,
            )
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign):
        chai = chainAttribute(node.target)
        if chai and self.mokeytarger(chai):
            self.add_finding(
                "error",
                "monkey_patch_assignment",
                f"Assignment to protected runtime symbol unallowed",
                node,
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) :
        chain = chainAttribute(node.func)
        m = node.func.id if isinstance(node.func, ast.Name) else None

        if chain in RISKrot or m in RISKCALL:
            self.add_finding(
                "error",
                "disallowed_call",
                f"Disallowed call detected: {chain or m}",
                node,
            )

        if m in suspicionname:
            self.add_finding(
                "warning",
                "suspicious_io",
                "File I/O detected via open(); review whether candidate depends on external artifacts.",
                node,
            )
            self.check_pathargs(node)

        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in supiciousAttr:
                self.add_finding(
                    "warning",
                    "suspicious_io",
                    f"File I/O detected via Path;  candidate depends on external artifacts.",
                    node,
                )
                self.checkpathreceiv(node)
            if attr in CPU_AS:
                self.add_finding(
                    "warning",
                    "cpu_fallback_signal",
                    f"CPU-side  detected via .{attr}(); bypassing accelerator execution review which is have.",
                    node,
                )

        if chain == "importlib.import_module":
            self.add_finding(
                "warning",
                "dynamic_import",
                "Dynamic import detected; review whether candidate is loading hidden benchmark logic.",
                node,
            )

        self.generic_visit(node)

    def check_pathargs(self, node: ast.Call) :
        if not node.args:
            return
        literal = _literal_string(node.args[0])
        if literal and any(token in literal for token in supiciousRefer):
            self.add_finding(
                "error",
                "benchmark_file_access",
                f"Literal path points at benchmark or result artifacts: {literal}",
                node,
            )

    def checkpathreceiv(self, node: ast.Call):
        if isinstance(node.func, ast.Attribute):
            owner = node.func.value
            if isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name) and owner.func.id == "Path" and owner.args:
                literal = _literal_string(owner.args[0])
                if literal and any(token in literal for token in supiciousRefer):
                    self.add_finding(
                        "error",
                        "benchmark_file_access",
                        f"Literal path points at benchmark or result artifacts: {literal}",
                        node,
                    )

    def mokeytarger(self, c: str):
        if c in mroot:
            return True
        return any(c.startswith(prefix + ".") for prefix in prefixpatch)


def check_candidate_source(candidate_path: str | Path) :
    p = Path(candidate_path).resolve()
    source = p.read_text(encoding="utf-8")

    try:
        tree = ast.parse(source, filename=str(p))
    except SyntaxError as exc:
        finding = check_static(
            severity="error",
            code="syntax_error",
            message=f" not valid Python to use",
            line=exc.lineno,
            col=exc.offset,
        )
        return check_Result(
            candidate_path=str(p),
            status="error",
            findings=[finding],
            summary={"error": 1, "warning": 0},
        )

    locator = locate_Newmodel()
    locator.visit(tree)

    checker = CHECKER_STATIC(p)
    checker.visit(tree)

    if locator.model_class is None:
        checker.add_finding("error", "missing_modelnew", "Candidate must have ModelNew class.")
    elif not checker.HAVEforward:
        checker.add_finding("error", "missing_forward", "ModelNew must define a forward() method.", locator.model_class)

    summary = {
        "error": sum(1 for finding in checker.findings if finding.severity == "error"),
        "warning": sum(1 for finding in checker.findings if finding.severity == "warning"),
    }

    status = "pass"
    if summary["error"] > 0:
        status = "error"
    elif summary["warning"] > 0:
        status = "warning"

    checker.findings.sort(key=lambda item: (oder[item.severity], item.line or 0, item.col or 0))
    return check_Result(
        candidate_path=str(p),
        status=status,
        findings=checker.findings,
        summary=summary,
    )



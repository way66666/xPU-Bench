
from pathlib import Path
import importlib.util

PROBLEM_PATH = Path(__file__).resolve().parents[1] / "benchmarks_torch_npu"
CORE_IDS = {
    1: [1, 2, 5, 7, 14, 18, 20],
    2: [1, 4, 6, 8, 12, 15, 18, 20],
    3: [1, 2, 5, 7, 11, 13, 15, 20],
}
HIGH_QUALITY_IDS = {
    1: [1, 2, 5, 11, 20],
    2: [4, 10, 11, 13, 17, 18],
    3: [1, 2, 10, 11, 13, 15, 20],
}


class q_Task:
    def __init__(self, task_id, name, level, path, code_content):
        self.task_id = task_id
        self.name = name
        self.level = level
        self.path = path
        self.code_content = code_content

    @property
    def remove_py(self):
        return self.path.stem


class LocalNpuBenchDataset:
    def __init__(
        self,
        level,
        base_Path=PROBLEM_PATH,
        task_ids=None,
        Id_range=None,
        Core=False,
        subset="all",
    ):
        self.level = level
        self.base_Path = Path(base_Path)
        self.task_dir = self.base_Path / f"level{level}"

        if task_ids is not None or Id_range is not None:
            self._filter_ids = set(task_ids or [])
            if Id_range is not None:
                start, end = Id_range
                self._filter_ids.update(range(start, end + 1))
        else:
            self._filter_ids = None

        self._tasks = self.load_tasks()

        if Core and subset == "all":
            subset = "Core"
        if subset == "Core":
            ids = CORE_IDS.get(self.level, [])
            available = set(self._tasks)
            self._tasks = {i: self._tasks[i] for i in ids if i in available}
        elif subset == "highquality":
            ids = HIGH_QUALITY_IDS.get(self.level, [])
            available = set(self._tasks)
            self._tasks = {i: self._tasks[i] for i in ids if i in available}
        elif subset != "all":
            raise ValueError(f"Unsupported subset: {subset}")

    def load_tasks(self):
        print("load task")
        import re
        ps = sorted(self.task_dir.glob("*.py"),
                       key=lambda p: (int(p.stem.split("_")[0]),
                                       p.name))
        tasks = {}
        for p in ps:
            try:
                task_id = int(p.name.split("_", 1)[0])
            except (IndexError, ValueError):
                continue
            if self._filter_ids is not None and task_id not in self._filter_ids:
                continue
            tasks[task_id] = q_Task(
                task_id=task_id,
                name=p.name,
                level=self.level,
                path=p,
                code_content=p.read_text(encoding="utf-8"),
            )
        return tasks

    def __len__(self):
        return len(self._tasks)

    def __iter__(self):
        return iter(self._tasks.values())

    def get_taskids(self):
        return sorted(self._tasks)

    def get_taskid(self, task_id):
        return self._tasks[task_id]

    def load_task_module(self, task_id):
        return Load_module(self.get_taskid(task_id))

    def get_Init_inputs(self, task_id):
        module = self.load_task_module(task_id)
        return module.init_model()

    def get_model_inputs(self, task_id):
        module = self.load_task_module(task_id)
        return module.get_model_inputs()

    def Create_task_model(self, task_id):
        module = self.load_task_module(task_id)
        return module.Model(*module.init_model())



    def core_subset(self):
        IDs = CORE_IDS.get(self.level, [])
        available = set(self.get_taskids())
        return  LocalNpuBenchDataset(
            level=self.level,
            base_Path=self.base_Path,
            task_ids=[tid for tid in IDs if tid in available],
        )


    def high_Quality_subset(self):
        ids = HIGH_QUALITY_IDS.get(self.level, [])
        available = set(self.get_taskids())
        return LocalNpuBenchDataset(
            level=self.level,
            base_Path=self.base_Path,
            task_ids=[tid for tid in ids if tid in available],
        )


def Load_module(task):
    module_Name = f"problem_level{task.level}_task{task.task_id}"
    s = importlib.util.spec_from_file_location(module_Name, task.path)
    module = importlib.util.module_from_spec(s)
    s.loader.exec_module(module)
    return module


def run_Module(module):
    import torch
    import torch_npu
# torch.npu.set_device(0) # 调试开关
    m = module.Model(*module.init_model())
    model_inputs = module.get_model_inputs()
    m.eval()
    with torch.no_grad():
        return m(*model_inputs)

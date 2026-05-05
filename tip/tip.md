# XpuBench Task Description

读取下面XPU Task的任务并且按照任务要求开始先相关代码并且上传实现自定义算子提供评测。

## 任务信息

- 难度level: `{level}`
- task_id: `{problem_id}`
- 任务文件名称: `{problem_name}`
- 文件存在地址: `{problem_path}`

## 任务目标

你可以参考下列给出的提示相关实现文件参考如何优化算子并且针对当前题目开始书写代码。

需要做到可加载并且可通过评测的方案。

你可以寻求一些算子融合机会一些去除或者使用低精度在中间结果。或者合并kernel以及相关的编排算子图优化。

文件内容需要包括：

* ModelNew文件必须要
* host跟kernel相关的c语言代码
* 编译相关命令跟代码
* python加载包代码

任务最终目标：是在保持计算数值正确性的前提下，自己书写算子通过融合或各种策略去实现获得一定的速度性能提升即为通过，其他都是无法通过。

## Tip技巧

* 可以通过官方文档或者一些flashattention以及书写高性能算子资料得到提示。
* 通用的自定义工程算子构建脚本、host launcher、kernel 实现、Python load 包、`ModelNew` 入口
* 确认好服务器本机的设备跟相关依赖版本很重要
* 先通过正确性才能性能测试

## 自定义算子注意tip

{tip_mustknown_block}

{examples_block}

## input_tip

{input_tip}

## task源码

```python
{task_code}
```

# 自测命令

```bash
{eval_command}
```

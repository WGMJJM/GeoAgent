"""兼容旧 Checkpoint 的内部消息标记。"""

import re

TASK_FEEDBACK_PREFIX = "任务关联结果（内部状态，不是用户答复）：\n"
RETIRED_TASK_CONTROL_PREFIX = "旧任务关联协议已停用：\n"


def is_retired_task_control(content: str) -> bool:
    """识别旧模型历史诱导的控制回复，包括不完整 JSON；不改变任何任务归属。"""
    return re.match(r'^\s*\{\s*"action"\s*:\s*"associate_task"', content) is not None

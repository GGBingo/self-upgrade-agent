"""self-upgrade-agent: 会自己变聪明的 Agent Harness。

设计目标
--------
用一条上下文管道把五个工程能力串起来，让 Agent 每一次运行都比上一次更准：

1. Skill 渐进式披露  —— 先给索引，按需加载完整内容，省 token
2. 上下文治理        —— token 预算、优先级、自动压缩
3. Tool calling 标准化 —— 抹平不同模型供应商的调用格式差异
4. 本地可观测性      —— SQLite 记录每一步，CLI 可回放、可统计
5. 自升级闭环        —— 失败案例沉淀经验 → 回归对比 → 优化 Skill 文档

核心承诺：零强制依赖。pip install 后即可使用，不需要 LangChain 等框架。
可选安装 tiktoken（精确计数）和 litellm（真实模型调用）。

作者: self-upgrade-agent contributors
许可: MIT
"""

# 顶级 API：让 `from self_upgrade_agent import Harness` 直接可用。
# 子模块仍可单独导入，零强依赖的承诺不变。
from .core import Harness, CompiledContext
from .eval import EvalRunner, EvalCase, EvalReport
from .upgrade import SkillOptimizer

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "Harness",
    "CompiledContext",
    "EvalRunner",
    "EvalCase",
    "EvalReport",
    "SkillOptimizer",
]

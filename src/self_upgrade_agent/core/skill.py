"""Skill 渐进式披露引擎（Progressive Disclosure）。

设计来源
--------
Anthropic 在 Agent Skills 规范中把渐进式披露列为核心原则：
不要让模型在会话开始就读完所有 Skill 文档，而是先只给「索引」
（名称 + 一句话描述），模型判断当前任务需要哪个，再按需加载完整内容。

目录约定：
    skills/
      code-review/
        SKILL.md          # 必需：YAML frontmatter + Markdown 正文
        references/       # 可选：补充资料，按需读取
        scripts/          # 可选：可执行脚本

SKILL.md 示例：
    ---
    name: code-review
    description: 审查代码并给出可执行的改进建议
    ---
    # 审查流程
    1. 先检查边界条件 ...

零依赖：frontmatter 只解析简单的 `key: value`，不引入 PyYAML。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 匹配开头的 --- frontmatter --- 区块，正文保留剩余部分。
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)
# 用于关键词匹配：英文按单词，中文按单字切分。
# 没有分词器时，单字切分比整串匹配有效得多（"演示技能" 能与 "演示技能用于测试" 命中）。
_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析 SKILL.md 的 frontmatter 与正文。

    只支持一层 `key: value`，这足够覆盖 name / description / version 等场景。
    解析失败时不抛异常，而是把整篇当作正文——让坏文件也能被索引发现。
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text.strip()

    header, body = match.group(1), match.group(2)
    data: dict[str, str] = {}
    for line in header.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        # 去掉值两侧可能的引号，避免 description: "xxx" 带出引号
        data[key.strip()] = value.strip().strip("\"'")
    return data, body.strip()


def _safe_name(name: str) -> str:
    """校验 Skill 名称，防止路径穿越（../etc/passwd）。"""
    if not name or name in (".", ".."):
        raise ValueError(f"无效的 Skill 名称: {name!r}")
    if "/" in name or "\\" in name:
        raise ValueError(f"Skill 名称不能包含路径分隔符: {name!r}")
    return name


@dataclass
class SkillMeta:
    """Skill 的轻量元数据——这是渐进式披露的第一层。"""

    name: str
    description: str
    path: Path
    version: str = "0.1.0"
    extra: dict[str, str] = field(default_factory=dict)

    def index_line(self) -> str:
        """用于生成索引的一行文本，刻意保持短小以节省 token。"""
        return f"- {self.name}: {self.description}"


@dataclass
class Skill:
    """完整 Skill——按需加载的第二层。"""

    meta: SkillMeta
    body: str
    resources: list[Path] = field(default_factory=list)

    def full_text(self) -> str:
        """拼出可注入上下文的完整文本，含资源清单。"""
        parts = [f"# Skill: {self.meta.name}", "", self.body]
        if self.resources:
            # 统一用 as_posix()，避免 Windows 下输出反斜杠影响跨平台一致性
            parts += ["", "## 可用资源", *[f"- {p.relative_to(self.meta.path.parent).as_posix()}" for p in self.resources]]
        return "\n".join(parts)


class SkillStore:
    """Skill 仓库：发现、索引、按需加载。

    典型用法：
        store = SkillStore("skills")
        system_prompt += store.index()          # 第一层：只给索引
        # 模型决定需要 code-review 后：
        skill = store.load("code-review")       # 第二层：加载全文
        context.add_text(Role.SKILL, skill.full_text())
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._cache: dict[str, Skill] = {}

    def discover(self) -> list[SkillMeta]:
        """扫描 root 下所有 SKILL.md，返回元数据列表。

        每次调用都重新扫描，保证 optimizer 写回新 Skill 后能立即被发现。
        目录按名称排序，确保索引输出稳定（对回归测试很重要）。
        """
        if not self.root.exists():
            return []

        metas: list[SkillMeta] = []
        for skill_file in sorted(self.root.glob("*/SKILL.md")):
            try:
                text = skill_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            data, _ = _parse_frontmatter(text)
            name = data.get("name") or skill_file.parent.name
            description = data.get("description") or "(无描述)"
            extra = {k: v for k, v in data.items() if k not in ("name", "description", "version")}
            metas.append(
                SkillMeta(
                    name=name,
                    description=description,
                    path=skill_file,
                    version=data.get("version", "0.1.0"),
                    extra=extra,
                )
            )
        return metas

    def index(self, header: str = "## 可用技能") -> str:
        """生成渐进式披露的索引块。

        这一步只输出 name + description，通常几十个 token；
        相比把全部 SKILL.md 塞进系统提示，可省下 90% 以上的 token。
        """
        metas = self.discover()
        if not metas:
            return ""
        lines = [header, *[m.index_line() for m in metas], "", '调用 load_skill(name="...") 获取完整文档。']
        return "\n".join(lines)

    def load(self, name: str) -> Skill:
        """按名称加载完整 Skill，结果缓存；文件更新后自动失效。"""
        name = _safe_name(name)
        cached = self._cache.get(name)
        skill_file = self.root / name / "SKILL.md"

        if cached and skill_file.stat().st_mtime <= cached.meta.path.stat().st_mtime:
            # 缓存有效：文件没有比缓存更新
            if cached.meta.path.stat().st_mtime == skill_file.stat().st_mtime:
                return cached

        if not skill_file.exists():
            raise FileNotFoundError(f"Skill {name!r} 不存在于 {self.root}")

        text = skill_file.read_text(encoding="utf-8")
        data, body = _parse_frontmatter(text)
        meta = SkillMeta(
            name=data.get("name") or name,
            description=data.get("description") or "(无描述)",
            path=skill_file,
            version=data.get("version", "0.1.0"),
            extra={k: v for k, v in data.items() if k not in ("name", "description", "version")},
        )
        resources = sorted(
            p for p in (self.root / name).rglob("*")
            if p.is_file() and p.name != "SKILL.md"
        )
        skill = Skill(meta=meta, body=body, resources=resources)
        self._cache[name] = skill
        return skill

    def load_many(self, names: list[str]) -> list[Skill]:
        return [self.load(n) for n in names]

    def match(self, task: str, top_k: int = 2) -> list[SkillMeta]:
        """根据任务文本关键词自动匹配最相关的 Skill。

        这是给「模型不主动选 Skill」的场景用的兜底策略：
        计算任务词集与 description 词集的交集大小，返回 top_k 个。
        """
        task_words = set(_WORD_RE.findall(task.lower()))
        scored: list[tuple[int, SkillMeta]] = []
        for meta in self.discover():
            desc_words = set(_WORD_RE.findall(meta.description.lower()))
            overlap = len(task_words & desc_words)
            if overlap:
                scored.append((overlap, meta))
        scored.sort(key=lambda item: -item[0])
        return [meta for _, meta in scored[:top_k]]

    def create(self, name: str, description: str, body: str, version: str = "0.1.0") -> Path:
        """创建或覆盖一个 Skill 目录，供 optimizer 自动写回使用。"""
        name = _safe_name(name)
        skill_dir = self.root / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        content = f"---\nname: {name}\ndescription: {description}\nversion: {version}\n---\n\n{body.strip()}\n"
        skill_file = skill_dir / "SKILL.md"
        skill_file.write_text(content, encoding="utf-8")
        self._cache.pop(name, None)  # 使缓存失效
        return skill_file

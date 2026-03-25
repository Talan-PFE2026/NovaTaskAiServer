from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined


class PromptRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._environment = Environment(
            loader=FileSystemLoader(str(root)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            undefined=StrictUndefined,
        )

    def render(self, feature: str, version: str, context: dict) -> tuple[str, str, str]:
        base_path = Path(feature) / version
        system_template = self._environment.get_template((base_path / "system.j2").as_posix())
        user_template = self._environment.get_template((base_path / "user.j2").as_posix())
        return (
            system_template.render(**context).strip(),
            user_template.render(**context).strip(),
            version,
        )

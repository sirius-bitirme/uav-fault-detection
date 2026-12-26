"""A text report that is printed while it is being built and can be saved at the end."""

from pathlib import Path


class TextReport:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, *lines: object) -> None:
        for line in lines:
            print(line)
            self.lines.append(str(line))

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines), encoding="utf-8")

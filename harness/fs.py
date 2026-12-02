import os
import re
from pathlib import Path

from harness.tools import Tool

MAX_CHARS = 200_000
GREP_SUFFIXES = {".md", ".json", ".txt"}
MAX_PATTERN_CHARS = 200


class PathEscapeError(Exception):
    """Raised when a path resolves outside the sandbox root."""


def resolve_inside(root: Path, path: str) -> Path:
    """Resolve path against root, following symlinks, and require it to stay inside root."""
    root_resolved = root.resolve()
    resolved = (root_resolved / path).resolve()
    if not resolved.is_relative_to(root_resolved):
        raise PathEscapeError(f"path escapes the sandbox root: {path}")
    return resolved


def fs_tools(root: Path) -> list[Tool]:
    root_resolved = root.resolve()

    def list_dir(path: str = ".") -> str:
        target = resolve_inside(root_resolved, path)
        names = [p.name + "/" if p.is_dir() else p.name for p in sorted(target.iterdir())]
        return "\n".join(names)

    def read_file(
        path: str, start_line: int | None = None, end_line: int | None = None
    ) -> str:
        target = resolve_inside(root_resolved, path)
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        first = max(start_line, 1) if start_line is not None else 1
        last = end_line if end_line is not None else len(lines)
        out = "\n".join(
            f"{n}: {lines[n - 1]}" for n in range(first, min(last, len(lines)) + 1)
        )
        if len(out) > MAX_CHARS:
            out = out[:MAX_CHARS] + "\n[truncated]"
        return out

    def grep(pattern: str, path: str = ".") -> str:
        if len(pattern) > MAX_PATTERN_CHARS:
            return f"error: pattern is {len(pattern)} characters; the limit is {MAX_PATTERN_CHARS}"
        target = resolve_inside(root_resolved, path)
        regex = re.compile(pattern, re.IGNORECASE)
        # Walk the path as the caller wrote it (symlinks unresolved) so results show the name the
        # model can pass back. Containment is still judged on the resolved file below.
        base = Path(os.path.normpath(root_resolved / path))
        if not base.is_relative_to(root_resolved) or base.resolve() != target:
            base = target
        if base.is_file():
            files = [base]  # a file named explicitly is searched whatever its suffix
        else:
            files = [f for f in sorted(base.rglob("*")) if f.suffix in GREP_SUFFIXES]
        matches: list[str] = []
        size = 0
        for f in files:
            real = f.resolve()
            # A symlink inside root can point outside it; skip those files.
            if not real.is_file() or not real.is_relative_to(root_resolved):
                continue
            rel = f.relative_to(root_resolved)
            text = real.read_text(encoding="utf-8", errors="replace")
            for n, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    entry = f"{rel}:{n}: {line}"
                    matches.append(entry)
                    size += len(entry) + 1
                if size > MAX_CHARS:
                    break
            if size > MAX_CHARS:
                break
        if not matches:
            return "no matches"
        out = "\n".join(matches)
        if len(out) > MAX_CHARS:
            out = out[:MAX_CHARS] + "\n[truncated]"
        return out

    return [
        Tool(
            "list_dir",
            "List the entries of a directory in the vault. Directories end with a slash.",
            {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path relative to the vault root. Defaults to '.'.",
                    }
                },
                "additionalProperties": False,
            },
            list_dir,
        ),
        Tool(
            "read_file",
            "Read a text file from the vault with line numbers. Use start_line and end_line "
            "(1-indexed, inclusive) to read part of a long file.",
            {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the vault root.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to return. Defaults to the start of the file.",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to return, inclusive. Defaults to the end of the file.",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            read_file,
        ),
        Tool(
            "grep",
            "Search the vault's .md, .json and .txt files recursively with a case-insensitive "
            "regular expression (pattern up to 200 characters). A file named in path is "
            "searched whatever its suffix. Returns relpath:line: text for each matching line.",
            {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory to search, relative to the vault root. Defaults to '.'.",
                    },
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            grep,
        ),
    ]

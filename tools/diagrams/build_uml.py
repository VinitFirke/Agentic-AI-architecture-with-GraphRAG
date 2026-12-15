"""Build Archify class-diagram JSONs from the Python source of one checkout.

One diagram per part of the package: one per subpackage (server, station), and the
modules directly in the package (wire.py) join TOP_LEVEL_PART. One diagram for all
code does not fit: Archify allows 13 rows of 3 boxes. SPLIT_PARTS divides a subpackage
that is too big. A box of another part that a part uses is drawn in a last row, marked
"other UML", without its members.

The code is parsed with `ast`, never imported, so no project dependency
(RealSense, MediaPipe, OpenCV) has to be installed.

Usage:
    python -I tools/diagrams/build_uml.py <repo-root> <output-dir> [--title-suffix TEXT]
    (writes <output-dir>/uml_<part>.json)

Exit codes: 0 written, 1 a part does not fit, 3 no package found (the caller shows a
placeholder).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE = "assembly_assistant"
COLUMNS = 3  # Archify advice for class diagrams: at most 3 columns, add rows instead
MAX_ROWS = 13  # rows 0..12 allowed by the class schema
CONSTANT = re.compile(r"^_?[A-Z][A-Z0-9_]*$")
NO_PACKAGE_EXIT = 3
TOO_BIG_EXIT = 1
TOP_LEVEL_PART = "station"  # modules directly in the package (wire.py) join this part
# Modules of a subpackage that is too big for one diagram -> their own part
SPLIT_PARTS = {"server.vlm": "vlm", "server.prompts": "vlm"}


class TooManyRows(ValueError):
    """A part needs more rows than Archify allows."""


@dataclass
class Box:
    id: str
    label: str
    sublabel: str
    attributes: list[dict] = field(default_factory=list)
    methods: list[dict] = field(default_factory=list)


@dataclass
class Module:
    dotted: str  # assembly_assistant.station.ui.overlays
    group: str  # station.ui
    box: Box
    classes: list[Box] = field(default_factory=list)
    class_names: dict[str, str] = field(default_factory=dict)  # class name -> box id
    imports: list[tuple[str, str | None]] = field(default_factory=list)  # (module, name)
    bases: list[tuple[str, list[str]]] = field(default_factory=list)  # (class id, base names)
    attr_types: list[tuple[str, str]] = field(default_factory=list)  # (class id, type text)
    signature_types: list[tuple[str, str]] = field(default_factory=list)  # (class id, text)


def make_id(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", text).strip("_") or "x"


def visibility(name: str) -> str:
    if name.startswith("__") and name.endswith("__"):
        return "public"
    return "private" if name.startswith("_") else "public"


def unparse(node: ast.AST | None) -> str | None:
    return ast.unparse(node) if node is not None else None


def literal_type(value: ast.AST) -> str | None:
    if isinstance(value, ast.Constant) and value.value is not None:
        return type(value.value).__name__
    if isinstance(value, ast.Tuple):
        return "tuple"
    if isinstance(value, ast.Dict):
        return "dict"
    if isinstance(value, ast.List):
        return "list"
    return None


def parameters(args: ast.arguments, skip_self: bool) -> str:
    items = list(args.posonlyargs) + list(args.args)
    if skip_self and items and items[0].arg in ("self", "cls"):
        items = items[1:]

    def fmt(a: ast.arg) -> str:
        return f"{a.arg}: {unparse(a.annotation)}" if a.annotation else a.arg

    parts = [fmt(a) for a in items]
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    parts += [fmt(a) for a in args.kwonlyargs]
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def method(fn: ast.FunctionDef | ast.AsyncFunctionDef, in_class: bool) -> dict:
    entry = {"name": fn.name, "visibility": visibility(fn.name)}
    params = parameters(fn.args, skip_self=in_class)
    if params:
        entry["parameters"] = params
    if fn.returns is not None:
        entry["returns"] = unparse(fn.returns)
    decorators = {unparse(d) for d in fn.decorator_list}
    if in_class and decorators & {"staticmethod", "classmethod"}:
        entry["static"] = True
    if in_class and "abstractmethod" in " ".join(decorators):
        entry["abstract"] = True
    return entry


def class_attributes(cls: ast.ClassDef) -> list[dict]:
    """Class-level annotated fields (dataclasses) plus `self.x` set in __init__."""
    found: dict[str, str | None] = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            found[stmt.target.id] = unparse(stmt.annotation)
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            param_types = {a.arg: unparse(a.annotation) for a in stmt.args.args if a.annotation}
            for node in ast.walk(stmt):
                target, annotation, value = None, None, None
                if isinstance(node, ast.AnnAssign):
                    target, annotation, value = node.target, node.annotation, node.value
                elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                    target, value = node.targets[0], node.value
                if not (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    continue
                kind = unparse(annotation)
                if kind is None and isinstance(value, ast.Name):
                    kind = param_types.get(value.id)
                if kind is None and value is not None:
                    kind = literal_type(value)
                if target.attr not in found or found[target.attr] is None:
                    found[target.attr] = kind
    result = []
    for name, kind in found.items():
        entry = {"name": name, "visibility": visibility(name)}
        if kind:
            entry["type"] = kind
        result.append(entry)
    return result


def module_constants(tree: ast.Module) -> list[dict]:
    result = []
    for stmt in tree.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name, kind = stmt.target.id, unparse(stmt.annotation)
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name, kind = stmt.targets[0].id, literal_type(stmt.value)
        else:
            continue
        if CONSTANT.match(name):
            entry = {"name": name, "visibility": visibility(name), "static": True}
            if kind:
                entry["type"] = kind
            result.append(entry)
    return result


def collect_imports(tree: ast.Module, dotted: str) -> list[tuple[str, str | None]]:
    """Every import of this package, including ones under `if TYPE_CHECKING:`."""
    package_parts = dotted.split(".")[:-1]
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parent = package_parts[: len(package_parts) - (node.level - 1)]
                base = ".".join(parent + ([base] if base else []))
            found += [(base, alias.name) for alias in node.names]
    return [(mod, name) for mod, name in found if mod.split(".")[0] == PACKAGE]


def parse_module(path: Path, package_root: Path) -> Module:
    relative = path.relative_to(package_root.parent).with_suffix("")
    dotted = ".".join(relative.parts)
    group = ".".join(relative.parts[1:-1]) or PACKAGE
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    box = Box(id=make_id("mod_" + dotted), label=f"{path.name}", sublabel=f"«module» {group}")
    box.attributes = module_constants(tree)
    module = Module(dotted=dotted, group=group, box=box)
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            box.methods.append(method(stmt, in_class=False))
        elif isinstance(stmt, ast.ClassDef):
            decorators = " ".join(unparse(d) for d in stmt.decorator_list)
            sublabel = "«dataclass»" if "dataclass" in decorators else "class"
            cls_id = make_id(f"cls_{dotted}_{stmt.name}")
            cls = Box(id=cls_id, label=stmt.name, sublabel=sublabel)
            cls.attributes = class_attributes(stmt)
            cls.methods = [
                method(item, in_class=True)
                for item in stmt.body
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            module.classes.append(cls)
            module.class_names[stmt.name] = cls.id
            module.bases.append((cls.id, [unparse(b) for b in stmt.bases]))
            module.attr_types += [(cls.id, a["type"]) for a in cls.attributes if "type" in a]
            module.signature_types += [
                (cls.id, f"{m.get('parameters', '')} {m.get('returns', '')}") for m in cls.methods
            ]
    module.imports = collect_imports(tree, dotted)
    return module


def is_empty(module: Module) -> bool:
    return not (module.box.attributes or module.box.methods or module.classes)


def relationships(modules: list[Module]) -> list[dict]:
    by_dotted = {m.dotted: m for m in modules}
    class_ids = {name: cid for m in modules for name, cid in m.class_names.items()}
    edges: dict[tuple[str, str], dict] = {}

    def add(src: str, dst: str, kind: str, label: str) -> None:
        if src != dst and (src, dst) not in edges:
            edges[(src, dst)] = {"from": src, "to": dst, "kind": kind, "label": label}

    for m in modules:
        for cls in m.classes:
            add(m.box.id, cls.id, "composition", "defines")
        for cls_id, bases in m.bases:
            for base in bases:
                if base.split(".")[-1] in class_ids:
                    add(cls_id, class_ids[base.split(".")[-1]], "inheritance", "")
        for cls_id, type_text in m.attr_types:
            for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", type_text):
                if name in class_ids:
                    add(cls_id, class_ids[name], "association", "has")
        for cls_id, type_text in m.signature_types:
            for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", type_text):
                if name in class_ids:
                    add(cls_id, class_ids[name], "dependency", "uses")
        for target_mod, name in m.imports:
            if name and f"{target_mod}.{name}" in by_dotted:  # from pkg import module
                target = by_dotted[f"{target_mod}.{name}"]
                if not is_empty(target):
                    add(m.box.id, target.box.id, "dependency", "imports")
            elif target_mod in by_dotted:
                target = by_dotted[target_mod]
                cls_id = target.class_names.get(name or "")
                if cls_id:
                    add(m.box.id, cls_id, "dependency", "uses")
                elif not is_empty(target):
                    add(m.box.id, target.box.id, "dependency", "uses")
    result = list(edges.values())
    for i, edge in enumerate(result):
        edge["id"] = f"rel_{i}"
        if not edge["label"]:
            del edge["label"]
    return result


def part_of(module: Module) -> str:
    parts = module.dotted.split(".")
    split = SPLIT_PARTS.get(".".join(parts[1:]))
    if split:
        return split
    return parts[1] if len(parts) > 2 else TOP_LEVEL_PART


def type_item(box: Box, row: int, col: int, members: bool = True) -> dict:
    item = {"id": box.id, "label": box.label, "kind": "class", "sublabel": box.sublabel}
    item["row"], item["col"] = row, col
    if members and box.attributes:
        item["attributes"] = box.attributes
    if members and box.methods:
        item["methods"] = box.methods
    return item


def place(part: str, modules: list[Module], foreign: list[Box], foreign_part: dict) -> list[dict]:
    """One block of rows per subpackage; each module is followed by its classes.

    The boxes of other parts that this part uses come last, without members.
    """
    types, row = [], 0
    groups: dict[str, list[Module]] = {}
    for m in modules:
        groups.setdefault(m.group, []).append(m)
    blocks = [[b for m in group for b in [m.box, *m.classes]] for group in groups.values()]
    for boxes in blocks:
        for i, box in enumerate(boxes):
            types.append(type_item(box, row + i // COLUMNS, i % COLUMNS))
        row += (len(boxes) + COLUMNS - 1) // COLUMNS
    for i, box in enumerate(foreign):
        item = type_item(box, row + i // COLUMNS, i % COLUMNS, members=False)
        item["sublabel"] = f"{box.sublabel} · other UML: {foreign_part[box.id]}"
        types.append(item)
    row += (len(foreign) + COLUMNS - 1) // COLUMNS
    if row > MAX_ROWS:
        raise TooManyRows(
            f"UML part '{part}' needs {row} rows but Archify allows {MAX_ROWS}. "
            "Split this part further in build_uml.py (see part_of)."
        )
    return types


def build(repo_root: Path, title_suffix: str) -> dict[str, dict] | None:
    """Part name -> class diagram. None if the package has no code. Raises TooManyRows."""
    package_root = repo_root / "src" / PACKAGE
    if not package_root.is_dir():
        return None
    files = sorted(p for p in package_root.rglob("*.py") if "__pycache__" not in p.parts)
    modules = [parse_module(p, package_root) for p in files]
    modules = [m for m in modules if not is_empty(m)]  # skip empty __init__.py files
    if not modules:
        return None
    modules.sort(key=lambda m: (m.group.count("."), m.group, m.dotted))

    all_edges = relationships(modules)  # over all parts, so edges between parts are found
    boxes = {b.id: b for m in modules for b in [m.box, *m.classes]}
    box_part = {b.id: part_of(m) for m in modules for b in [m.box, *m.classes]}
    parts: dict[str, list[Module]] = {}
    for m in modules:
        parts.setdefault(part_of(m), []).append(m)

    diagrams = {}
    for part in sorted(parts):
        ids = {b.id for m in parts[part] for b in [m.box, *m.classes]}
        # A box of another part gets one edge only (it is there for context, and more ends
        # on one side would overlap).
        edges, foreign = [], []
        for edge in all_edges:
            if edge["from"] not in ids:
                continue
            if edge["to"] not in ids:
                if edge["to"] in foreign:
                    continue
                foreign.append(edge["to"])
            edges.append(dict(edge))
        for i, edge in enumerate(edges):
            edge["id"] = f"rel_{i}"
        title = f"{PACKAGE}.{part}: modules and classes"
        if part == TOP_LEVEL_PART:
            title = f"{PACKAGE}.{part} (+ top-level modules): modules and classes"
        if title_suffix:
            title += f" ({title_suffix})"
        types = place(part, parts[part], [boxes[i] for i in foreign], box_part)
        diagrams[part] = {
            "schema_version": 1,
            "diagram_type": "class",
            "meta": {
                "title": title,
                "subtitle": "Generated from the source code. Module boxes list functions and "
                "constants; class boxes list attributes and methods. Boxes marked 'other UML' "
                "belong to another part and are shown only because this part uses them.",
                "output": f"uml_{part}.html",
                "quality_profile": "standard",
                "feedback_links": False,
            },
            "layout": {"mode": "grid"},
            "types": types,
            "relationships": edges,
        }
    return diagrams


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--title-suffix", default="")
    args = parser.parse_args()

    try:
        diagrams = build(args.repo_root, args.title_suffix)
    except TooManyRows as err:
        print(err, file=sys.stderr)
        return TOO_BIG_EXIT
    if diagrams is None:
        print(f"No Python code in src/{PACKAGE} under {args.repo_root}", file=sys.stderr)
        return NO_PACKAGE_EXIT
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for part, diagram in diagrams.items():
        path = args.output_dir / f"uml_{part}.json"
        path.write_text(json.dumps(diagram, indent=2) + "\n", encoding="utf-8")
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

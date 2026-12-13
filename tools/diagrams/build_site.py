"""Build the diagram site: UML pages (one per package part) and one architecture page per branch.

Reads every `origin/*` branch (except experiment/* and gh-pages), renders its
diagrams with Archify, and writes them into the site folder. Branches that
existed in an earlier build but are gone from GitHub stay in the site as
"archived" with their last diagrams.

Usage:
    python -I tools/diagrams/build_site.py --repo . --archify <archify checkout> --site <dir>
        [--repo-url https://github.com/OWNER/REPO] [--default-branch main]
"""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_uml  # noqa: E402  (sibling script, not an installed package)

HERE = Path(__file__).resolve().parent
EXCLUDED = ["experiment/*", "gh-pages", "HEAD"]
ARCHITECTURE_FILE = Path("diagrams") / "architecture.json"
NODE = os.environ.get("NODE", "node")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def remote_branches(repo: Path) -> dict[str, str]:
    """Branch name -> commit sha, for every branch on origin we show."""
    out = git(repo, "for-each-ref", "--format=%(refname) %(objectname)", "refs/remotes/origin")
    branches = {}
    for line in out.splitlines():
        ref, sha = line.split()
        name = ref.removeprefix("refs/remotes/origin/")
        if not any(fnmatch(name, pattern) for pattern in EXCLUDED):
            branches[name] = sha
    return branches


def slug(name: str) -> str:
    return name.replace("/", "--")


def export_tree(repo: Path, sha: str, target: Path) -> None:
    data = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", sha],
        check=True,
        capture_output=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(target, filter="data")


def placeholder(target: Path, title: str, message: str, detail: str = "") -> None:
    page = (HERE / "placeholder.html").read_text(encoding="utf-8")
    page = page.replace("{{title}}", html.escape(title))
    page = page.replace("{{message}}", html.escape(message))
    page = page.replace("{{detail}}", html.escape(detail))
    target.write_text(page, encoding="utf-8")


def archify(archify_root: Path, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "ARCHIFY_UPDATE_CHECK_DISABLED": "1"}
    return subprocess.run(
        [NODE, str(archify_root / "archify" / "bin" / "archify.mjs"), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )


def render(archify_root: Path, kind: str, source: Path, target: Path) -> str | None:
    """Render one diagram. Returns None on success, else the error text."""
    result = archify(
        archify_root,
        "deliver",
        kind,
        str(source),
        target.name,
        "--json",
        "--no-update-notice",
        "--quality",
        "standard",
        cwd=target.parent,
    )
    for receipt in target.parent.glob("*.delivery.json"):
        receipt.unlink()
    if result.returncode == 0:
        return None
    return failure_text(result)


def failure_text(result: subprocess.CompletedProcess) -> str:
    try:
        report = json.loads(result.stdout)
        problems = [
            f"{d.get('rule', '')}: {d.get('message', '')}" for d in report.get("diagnostics", [])
        ]
        if problems:
            return "\n".join(problems)
        return report.get("error", {}).get("message") or result.stdout[-2000:]
    except (json.JSONDecodeError, AttributeError):
        return (result.stderr or result.stdout)[-2000:]


def export_svg(archify_root: Path, kind: str, source: Path, target: Path) -> bool:
    result = archify(
        archify_root,
        "export-svg",
        kind,
        str(source),
        str(target.with_suffix("")),
        "--theme",
        "light",
        "--json",
        "--quality",
        "standard",
        cwd=target.parent,
    )
    return result.returncode == 0 and target.is_file()


def placeholder_svg(target: Path, message: str) -> None:
    target.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="120" viewBox="0 0 800 120">'
        '<rect width="800" height="120" rx="8" fill="#f3f4f6" stroke="#d1d5db"/>'
        '<text x="400" y="66" text-anchor="middle" font-family="sans-serif" font-size="18" '
        f'fill="#4b5563">{html.escape(message)}</text></svg>\n',
        encoding="utf-8",
    )


def build_branch(
    repo: Path, archify_root: Path, name: str, sha: str, out: Path, previews: Path | None
) -> dict:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    entry = {"name": name, "slug": slug(name), "sha": sha, "status": "active"}

    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "tree"
        tree.mkdir()
        export_tree(repo, sha, tree)
        work = Path(tmp) / "work"
        work.mkdir()

        uml_sources: dict[str, tuple[Path, str]] = {}  # part -> (JSON, status)
        try:
            diagrams = build_uml.build(tree, title_suffix=name)
        except build_uml.TooManyRows as err:  # never stop the whole site for one branch
            entry["uml"] = "error"
            placeholder(out / "uml.html", f"UML · {name}", "The UML does not fit.", str(err))
        else:
            if diagrams is None:
                entry["uml"] = "placeholder"
                placeholder(
                    out / "uml.html",
                    f"UML · {name}",
                    f"No Python code in src/{build_uml.PACKAGE} on this branch yet.",
                )
            else:
                entry["uml_parts"] = list(diagrams)
                for part, diagram in diagrams.items():
                    uml_json = work / f"uml_{part}.json"
                    uml_json.write_text(json.dumps(diagram, indent=2), encoding="utf-8")
                    target = out / f"uml_{part}.html"
                    error = render(archify_root, "class", uml_json, target)
                    uml_sources[part] = (uml_json, "error" if error else "ok")
                    if error:
                        title = f"UML {part} · {name}"
                        placeholder(target, title, "UML rendering failed.", error)
                statuses = [status for _, status in uml_sources.values()]
                entry["uml"] = "error" if "error" in statuses else "ok"

        arch_json = tree / ARCHITECTURE_FILE
        if not arch_json.is_file():
            entry["architecture"] = "placeholder"
            placeholder(
                out / "architecture.html",
                f"Architecture · {name}",
                "No architecture diagram on this branch yet.",
                f"Add {ARCHITECTURE_FILE.as_posix()} to this branch to show one here.",
            )
        else:
            error = render(archify_root, "architecture", arch_json, out / "architecture.html")
            entry["architecture"] = "error" if error else "ok"
            if error:
                placeholder(
                    out / "architecture.html",
                    f"Architecture · {name}",
                    f"{ARCHITECTURE_FILE.as_posix()} is not a valid Archify diagram.",
                    error,
                )

        if previews is not None:
            jobs = [
                ("class", source, status, f"uml_{part}.svg", f"UML {part}")
                for part, (source, status) in uml_sources.items()
            ] or [("class", None, "missing", "uml.svg", "UML")]
            jobs.append(
                (
                    "architecture",
                    arch_json,
                    entry["architecture"],
                    "architecture.svg",
                    "architecture",
                )
            )
            for kind, source, status, filename, label in jobs:
                svg = previews / filename
                if svg.exists():
                    svg.unlink()
                if status != "ok" or not export_svg(archify_root, kind, source, svg):
                    placeholder_svg(svg, f"No {label} diagram on {name} yet")
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--archify", type=Path, required=True, help="Archify repository checkout")
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--repo-url", default="")
    parser.add_argument("--default-branch", default="main")
    args = parser.parse_args()
    site: Path = args.site.resolve()
    site.mkdir(parents=True, exist_ok=True)
    archify_root = args.archify.resolve()

    manifest_path = site / "branches.json"
    previous = {}
    if manifest_path.is_file():
        previous = {b["name"]: b for b in json.loads(manifest_path.read_text())["branches"]}

    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries = []
    failures = 0
    for name, sha in sorted(remote_branches(args.repo).items()):
        print(f"Building {name} @ {sha[:7]}", flush=True)
        previews = None
        if name == args.default_branch:
            previews = site / "preview"
            previews.mkdir(exist_ok=True)
        entry = build_branch(
            args.repo, archify_root, name, sha, site / "branches" / slug(name), previews
        )
        entry["built_at"] = now
        failures += [entry["uml"], entry["architecture"]].count("error")
        entries.append(entry)

    active = {e["name"] for e in entries}
    for name, old in previous.items():
        if name not in active and (site / "branches" / old["slug"]).is_dir():
            print(f"Keeping archived branch {name}")
            entries.append({**old, "status": "archived"})

    def order(entry: dict) -> tuple:
        return (entry["status"] != "active", entry["name"] != args.default_branch, entry["name"])

    entries.sort(key=order)
    manifest = {
        "repo_url": args.repo_url,
        "default_branch": args.default_branch,
        "generated_at": now,
        "branches": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(HERE / "site" / "index.html", site / "index.html")
    (site / ".nojekyll").touch()
    print(f"Built {len(active)} active and {len(entries) - len(active)} archived branches.")
    if failures:
        print(f"::warning::{failures} diagram(s) failed to render; see the branch pages.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

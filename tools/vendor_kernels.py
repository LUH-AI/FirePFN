# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, the FirePFN authors.
"""Vendor the Triton kernels FirePFN uses from mamba-ssm and flash-linear-attention (fla).

Why: importing any submodule of ``mamba_ssm`` or ``fla`` runs the package ``__init__`` files,
which import every model of both libraries -- the Mamba-3 MIMO TileLang kernels, CuTe kernels,
``quack`` and its torch custom ops, ``transformers`` -- although FirePFN runs a handful of
Triton kernels. That costs ~5-10 s in every fresh process (measured on a GB10).

What: the minimal set of modules reachable from the SEEDS below, following every import of
the two libraries to the module that *defines* the imported name (so no package ``__init__``
code is needed), is copied to ``firepfn/_vendor/{fla,mamba_ssm}`` with these modifications:

* imports of ``fla`` / ``mamba_ssm`` point at ``firepfn._vendor.<lib>.<defining module>``;
* ``@triton.autotune(...)`` becomes ``@firepfn.model.kernel_autotune.autotune(...)`` (same
  arguments; shipped launch configurations instead of runtime benchmarking);
* package ``__init__`` files are empty (``fla``'s only defines ``__version__``).

Run from the repository root with an environment that has the upstream packages installed:

    python tools/vendor_kernels.py            # writes firepfn/_vendor
"""
from __future__ import annotations

import argparse
import ast
import importlib.metadata as md
import importlib.util
import shutil
from pathlib import Path

LIBS = {"fla": "flash-linear-attention", "mamba_ssm": "mamba-ssm"}
LICENSES = {"fla": "MIT", "mamba_ssm": "Apache-2.0"}
SEEDS = [
    "mamba_ssm.ops.triton.mamba3.mamba3_siso_combined",   # Hydra2 scan (firepfn/model/hydra2.py)
    "mamba_ssm.ops.triton.layernorm_gated",               # Hydra2 gated RMSNorm
    "fla.layers.gated_deltanet",                          # GatedDeltaNet (firepfn/model/deltanet.py)
]
VENDOR_PKG = "firepfn._vendor"
AUTOTUNE_IMPORT = "from firepfn.model.kernel_autotune import autotune as _firepfn_autotune"

# Source patches beyond the import rewrite: (module, upstream text, replacement, why).
PATCHES = [
    ("fla.backends",
     "    module_path = f'fla.ops.{operation}.backends'\n"
     "    # an existing registry does not guarantee that all of the owner's backends are loaded.\n"
     "    importlib.import_module(module_path)\n",
     "    # firepfn: optional backends of string-dispatched operations ('cp': Triton-Ascend) are\n"
     "    # not vendored; importing fla.ops.<op>.backends would load all of upstream fla. The\n"
     "    # default (Triton) implementation is used.\n",
     "string @dispatch('<op>') imported upstream fla.ops.<op>.backends"),
]


class Source:
    def __init__(self):
        self.roots = {lib: Path(importlib.util.find_spec(lib).submodule_search_locations[0]).parent
                      for lib in LIBS}

    def path(self, mod: str) -> Path | None:
        base = self.roots[mod.split(".")[0]] / mod.replace(".", "/")
        if (base / "__init__.py").exists():
            return base / "__init__.py"
        return base.with_suffix(".py") if base.with_suffix(".py").exists() else None

    def is_pkg(self, mod: str) -> bool:
        p = self.path(mod)
        return p is not None and p.name == "__init__.py"


def absolute(mod: str, node: ast.ImportFrom, mod_is_pkg: bool) -> str | None:
    if node.level == 0:
        return node.module
    base = mod.split(".") if mod_is_pkg else mod.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def ours(mod: str | None) -> bool:
    return bool(mod) and mod.split(".")[0] in LIBS


def resolve(src: Source, mod: str, name: str, depth: int = 0) -> tuple[str, str]:
    """(defining module, name there) for `from mod import name`."""
    if not src.is_pkg(mod):
        return mod, name
    if src.path(f"{mod}.{name}"):
        return f"{mod}.{name}", ""                     # a submodule: `from pkg import submodule`
    tree = ast.parse(src.path(mod).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if (a.asname or a.name) == name:
                    origin = absolute(mod, node, True)
                    if ours(origin) and depth < 20:
                        return resolve(src, origin, a.name, depth + 1)
    return mod, name                                   # defined in the package __init__ itself


def import_edits(src: Source, mod: str, tree: ast.Module, lines: list[str]):
    """Text edits rewriting imports of the two libraries; and the modules they need."""
    edits, needed = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(ours(a.name) for a in node.names):
            if not all(ours(a.name) for a in node.names):
                raise SystemExit(f"{mod}:{node.lineno}: mixed import, split it upstream")
            parts = []
            for a in node.names:
                needed.append(a.name)
                if a.asname is None:   # `import fla.x` binds `fla`; nothing in the closure does this
                    raise SystemExit(f"{mod}:{node.lineno}: `import {a.name}` without alias")
                parts.append(f"import {VENDOR_PKG}.{a.name} as {a.asname}")
            edits.append((node, "; ".join(parts)))
        elif isinstance(node, ast.ImportFrom):
            origin = absolute(mod, node, src.is_pkg(mod))
            if not ours(origin):
                continue
            groups: dict[str, list[str]] = {}
            stmts = []
            for a in node.names:
                if a.name == "*":
                    raise SystemExit(f"{mod}:{node.lineno}: star import")
                where, name = resolve(src, origin, a.name)
                needed.append(where)
                if name == "":       # submodule
                    parent, _, leaf = where.rpartition(".")
                    stmts.append(f"from {VENDOR_PKG}.{parent} import {leaf}"
                                 + (f" as {a.asname}" if a.asname and a.asname != leaf else ""))
                else:
                    groups.setdefault(where, []).append(
                        name + (f" as {a.asname}" if (a.asname or a.name) != name else ""))
            stmts += [f"from {VENDOR_PKG}.{w} import {', '.join(ns)}" for w, ns in groups.items()]
            edits.append((node, "; ".join(stmts)))
    return edits, needed


def autotune_edits(tree: ast.Module):
    edits = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and ast.unparse(d.func) == "triton.autotune":
                    edits.append((d.func, "_firepfn_autotune"))
    return edits


def apply(text: str, edits) -> str:
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def pos(lineno, col):
        # ast columns are utf-8 byte offsets
        line = lines[lineno - 1]
        return offsets[lineno - 1] + len(line.encode()[:col].decode())

    out = text
    for node, new in sorted(edits, key=lambda e: (e[0].lineno, e[0].col_offset), reverse=True):
        a, b = pos(node.lineno, node.col_offset), pos(node.end_lineno, node.end_col_offset)
        out = out[:a] + new + out[b:]
    return out


def header(mod: str) -> str:
    lib = mod.split(".")[0]
    rel = mod.replace(".", "/") + ".py"
    return (f"# SPDX-License-Identifier: {LICENSES[lib]}\n"
            f"# Vendored by tools/vendor_kernels.py from {LIBS[lib]} {md.version(LIBS[lib])} "
            f"({rel}), {LICENSES[lib]} (firepfn/_vendor/{lib}/LICENSE).\n"
            f"# Modified: imports point at {VENDOR_PKG}; @triton.autotune -> "
            "firepfn.model.kernel_autotune.autotune"
            + "".join(f"; {why}" for target, _, _, why in PATCHES if target == mod) + ".\n")


def add_import(text: str, line: str) -> str:
    """Insert `line` after the module docstring and `from __future__` imports."""
    tree = ast.parse(text)
    after = 0
    for node in tree.body:
        if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str) and after == 0) or \
                (isinstance(node, ast.ImportFrom) and node.module == "__future__"):
            after = node.end_lineno
        else:
            break
    lines = text.splitlines(keepends=True)
    return "".join(lines[:after] + [line + "\n"] + lines[after:])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("firepfn/_vendor"))
    args = ap.parse_args()
    src = Source()

    closure, todo = {}, list(SEEDS)
    while todo:
        mod = todo.pop()
        if mod in closure:
            continue
        path = src.path(mod)
        if path is None:
            raise SystemExit(f"cannot find module {mod}")
        text = path.read_text()
        tree = ast.parse(text)
        edits, needed = import_edits(src, mod, tree, text.splitlines())
        closure[mod] = (text, tree, edits)
        todo += [m for m in needed if m not in closure]

    if args.out.exists():
        shutil.rmtree(args.out)
    packages = set()
    for mod, (text, tree, edits) in sorted(closure.items()):
        lib = mod.split(".")[0]
        if src.is_pkg(mod):
            if mod != "fla":
                raise SystemExit(f"package __init__ needed: {mod}; vendor it by hand")
            continue                                      # written below
        tune = autotune_edits(tree)
        new = apply(text, edits + tune)
        for target, old, repl, _why in PATCHES:
            if target == mod:
                if new.count(old) != 1:
                    raise SystemExit(f"patch for {mod} does not apply; upstream changed")
                new = new.replace(old, repl)
        if tune:
            new = add_import(new, AUTOTUNE_IMPORT)
        out = args.out / (mod.replace(".", "/") + ".py")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(header(mod) + new)
        parts = mod.split(".")
        packages.update(".".join(parts[:i]) for i in range(1, len(parts)))

    for pkg in packages:
        init = args.out / pkg.replace(".", "/") / "__init__.py"
        body = f'__version__ = "{md.version("flash-linear-attention")}"\n' if pkg == "fla" else ""
        init.write_text(f"# Vendored package (tools/vendor_kernels.py); intentionally empty.\n{body}")
    (args.out / "__init__.py").write_text(
        '"""Vendored Triton kernels from mamba-ssm and flash-linear-attention; see '
        'tools/vendor_kernels.py and VENDORED.md."""\n')

    for lib, dist in LIBS.items():
        lic = next((f for f in md.distribution(dist).files or []
                    if Path(str(f)).name.upper().startswith(("LICENSE", "LICENCE"))), None)
        if lic is None:
            raise SystemExit(f"no license file in the {dist} distribution")
        shutil.copy(md.distribution(dist).locate_file(lic), args.out / lib / "LICENSE")

    rows = [f"| `{m}` | {LIBS[m.split('.')[0]]} {md.version(LIBS[m.split('.')[0]])} |"
            for m in sorted(closure) if not src.is_pkg(m)]
    (args.out / "VENDORED.md").write_text(
        "# Vendored kernels\n\nGenerated by `tools/vendor_kernels.py` (do not edit by hand; "
        "re-run it to upgrade).\nSeeds: " + ", ".join(f"`{s}`" for s in SEEDS) +
        "\n\n| Module | From |\n|---|---|\n" + "\n".join(rows) + "\n")
    print(f"Vendored {len(rows)} modules into {args.out}")


if __name__ == "__main__":
    main()

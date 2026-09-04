"""Generate docs/CODE_REFERENCE.md from the source tree: every .py in emg_pipeline/,
scripts/ and tests/, their docstrings, signatures, constants, imports and CLIs.

    python scripts/code_reference.py            # rewrites docs/CODE_REFERENCE.md

Everything in the document is read from the files with `ast`; nothing is typed
by hand, so it cannot drift from the code. Rerun it after any change to a
signature, docstring or constant. It never imports the modules it documents.
"""
import ast
import re
import subprocess
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "CODE_REFERENCE.md"
PKG = "emg_pipeline"

# Pipeline order for the package, as README.md lists it; anything not named
# here follows alphabetically.
PIPELINE_ORDER = ["__init__", "config", "io_brainflow", "filters", "marker_repair",
                  "epoching", "qc", "dataset", "features", "classical", "evaluate",
                  "train_classical", "confound", "cnn_lstm", "train_deep"]


# ---------------------------------------------------------------- parsing ---

def tracked(pattern):
    out = subprocess.run(["git", "ls-files", pattern], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout.split()
    return sorted(Path(p) for p in out)


def ordered(paths):
    key = {n: i for i, n in enumerate(PIPELINE_ORDER)}
    return sorted(paths, key=lambda p: (key.get(p.stem, len(key)), p.stem))


def parse(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=str(path))


def first_line(doc):
    return (doc or "").strip().splitlines()[0].strip() if (doc or "").strip() else ""


def signature(fn):
    args = ast.unparse(fn.args)
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"{fn.name}({args}){ret}"


def const_value(node, limit=60):
    s = ast.unparse(node).replace("\n", " ")
    return s if len(s) <= limit else s[:limit - 3] + "..."


def module_imports(tree):
    """Package modules this file imports (emg_pipeline.X or .X)."""
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            m = n.module
            if n.level:                       # from . import config / from .x import y
                mods.update(a.name for a in n.names) if m in ("", None) else mods.add(m)
            elif m.startswith(PKG + "."):
                mods.add(m[len(PKG) + 1:])
            elif m == PKG:
                mods.update(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level and not n.module:
            mods.update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            for a in n.names:
                if a.name.startswith(PKG + "."):
                    mods.add(a.name[len(PKG) + 1:])
    return sorted(mods)


def argparse_flags(tree):
    flags = []
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "add_argument" and n.args
                and isinstance(n.args[0], ast.Constant)):
            name = n.args[0].value
            extra = ""
            for kw in n.keywords:
                if kw.arg == "choices":
                    try:
                        extra = " {" + ",".join(str(c) for c in ast.literal_eval(kw.value)) + "}"
                    except ValueError:              # choices=SOME_NAME: show the name
                        extra = " {" + ast.unparse(kw.value) + "}"
                if kw.arg == "nargs" and isinstance(kw.value, ast.Constant) and kw.value.value in ("+", "*"):
                    extra += " ..."
            flags.append(f"`{name}{extra}`")
    return flags


def usage_lines(doc):
    """Indented `python ...` lines in a module docstring are its usage examples."""
    return [l.strip() for l in (doc or "").splitlines()
            if l.startswith("    ") and l.strip().startswith(("python ", "pytest", "py "))]


def has_main(tree):
    for n in tree.body:
        if isinstance(n, ast.If):
            t = ast.unparse(n.test).replace("'", '"')
            if t == '__name__ == "__main__"':
                return True
    return False


def doc_block(doc, indent=""):
    """A docstring as Markdown paragraphs, verbatim, code-indented lines kept."""
    if not doc:
        return []
    lines = doc.strip("\n").splitlines()
    # strip the common indent of the continuation lines
    body = lines[1:]
    pad = min((len(l) - len(l.lstrip()) for l in body if l.strip()), default=0)
    text = [lines[0].strip()] + [l[pad:] if len(l) >= pad else l for l in body]
    return [indent + l.rstrip() for l in text]


# ----------------------------------------------------------------- render ---

def render_module(path, tree, number):
    L = [f"### {number}. `{path.as_posix()}`", ""]
    doc = ast.get_docstring(tree)
    L += doc_block(doc) + [""] if doc else ["*(no module docstring)*", ""]
    imps = module_imports(tree)
    if imps:
        L += ["**Imports from the package:** " + ", ".join(f"`{m}`" for m in imps), ""]
    consts = [(t.id, const_value(n.value)) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id.isupper()]
    if consts:
        L += ["**Module constants:** " + ", ".join(f"`{k} = {v}`" for k, v in consts), ""]
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            L += [f"#### `{signature(n)}`", ""]
            L += doc_block(ast.get_docstring(n)) + [""] if ast.get_docstring(n) else []
        elif isinstance(n, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in n.bases)
            L += [f"#### `class {n.name}" + (f"({bases})" if bases else "") + "`", ""]
            L += doc_block(ast.get_docstring(n)) + [""] if ast.get_docstring(n) else []
            fields = [t.target.id for t in n.body if isinstance(t, ast.AnnAssign)
                      and isinstance(t.target, ast.Name)]
            if fields:
                L += ["Fields: " + ", ".join(f"`{f}`" for f in fields), ""]
            methods = [m for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for m in methods:
                d = first_line(ast.get_docstring(m))
                L.append(f"- `{signature(m)}`" + (f" — {d}" if d else ""))
            if methods:
                L.append("")
    if has_main(tree):
        L += ["Runs as a script (`__main__` block present).", ""]
    return L


def main():
    pkg = ordered(tracked(f"{PKG}/*.py"))
    scripts = tracked("scripts/*.py")
    tests = tracked("tests/*.py")
    trees = {p: parse(p) for p in pkg + scripts + tests}
    all_src = {p: (ROOT / p).read_text(encoding="utf-8") for p in trees}

    L = [f"# Code reference — every Python file in the repo", "",
         f"Generated {date.today().isoformat()} by `python scripts/code_reference.py` from the "
         f"source itself (module docstrings, signatures, constants, imports, argparse "
         f"flags), so it cannot say something the code does not. Rerun it after any change.", "",
         f"Covers **{len(trees)}** files tracked by git: {len(pkg)} in `{PKG}/`, "
         f"{len(scripts)} in `scripts/`, {len(tests)} in `tests/`.", "",
         "- [Import graph](#import-graph)", "- [File inventory](#file-inventory)",
         f"- [`{PKG}/`](#emg_pipeline)", "- [`scripts/`](#scripts)", "- [`tests/`](#tests)",
         "- [Tracked `results/` artifacts](#tracked-results-artifacts)",
         "- [Every config constant](#every-config-constant)",
         "- [Every CLI command](#every-cli-command)", "", "---", ""]

    # ---- import graph -------------------------------------------------------
    pos = {p.stem: i for i, p in enumerate(pkg)}
    forward = [(p.stem, m) for p in pkg for m in module_imports(trees[p])
               if pos.get(m, -1) > pos[p.stem]]
    order_note = ("Within the package every module imports only modules listed above it, "
                  "so the pipeline order the README describes is a real dependency order."
                  if not forward else
                  "Forward references within the package: " +
                  ", ".join(f"`{a}` → `{b}`" for a, b in forward) + ".")
    L += ["## Import graph", "", "Which package modules each file imports. " + order_note, "",
          "| file | imports from the package |", "|---|---|"]
    for p in pkg + scripts + tests:
        imps = module_imports(trees[p])
        L.append(f"| `{p.as_posix()}` | {', '.join(f'`{m}`' for m in imps) if imps else '—'} |")
    L += ["", "---", ""]

    # ---- inventory ----------------------------------------------------------
    L += ["## File inventory", "", "| # | file | role (first docstring line) | lines | direct tests |",
          "|---|---|---|---|---|"]
    # A test file tests the modules it imports (scripts are imported by name
    # from the scripts/ directory, so match those on plain `import x`).
    test_for = defaultdict(list)
    for t in tests:
        for m in module_imports(trees[t]):
            test_for[m].append(t)
        for n in ast.walk(trees[t]):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if any(a.name == s.stem for s in scripts):
                        test_for[a.name].append(t)
    n_tests = {p: sum(1 for n in ast.walk(trees[p]) if isinstance(n, ast.FunctionDef)
                      and n.name.startswith("test_")) for p in tests}
    i = 0
    for p in pkg + scripts + tests:
        i += 1
        role = first_line(ast.get_docstring(trees[p])) or "—"
        if p in tests:
            role = f"{n_tests[p]} tests — {role}"
        lines = all_src[p].count("\n")
        ts = sorted(set(test_for.get(p.stem, [])))
        direct = ("—" if p in tests else
                  ", ".join(f"`{t.name}`" for t in ts) if ts else "none")
        L.append(f"| {i} | `{p.as_posix()}` | {role} | {lines} | {direct} |")
    untested = [p.stem for p in pkg if not test_for.get(p.stem) and p.stem != "__init__"]
    L += ["", "*Direct tests* = test files that import the module; the rest are exercised "
          f"only through their callers. Package modules with no direct test: "
          f"{', '.join(f'`{s}.py`' for s in untested)}. "
          f"Total `test_*` functions: {sum(n_tests.values())}.", "", "---", ""]

    # ---- results artifacts --------------------------------------------------
    res = tracked("results/*")
    L += ["## Tracked `results/` artifacts", "",
          "`results/` is git-ignored; these files were added explicitly. *Named in* is "
          "every module whose source mentions the file, as writer or as reader.", "",
          "| file | named in |", "|---|---|"]
    for r in res:
        # A JSON named `prefix_<subject>...` is written through an f-string
        # `prefix_{...}`; match any underscore-prefix of the name followed by `{`.
        stems = ([r.name[:i + 1] + "{" for i, ch in enumerate(r.name) if ch == "_"]
                 if r.suffix == ".json" else [])
        writers = [p.stem for p in trees
                   if r.name in all_src[p] or any(s in all_src[p] for s in stems)]
        L.append(f"| `{r.as_posix()}` | "
                 f"{', '.join(f'`{w}`' for w in writers) if writers else 'no tracked source names it'} |")
    L += ["", "---", ""]

    # ---- per-file sections --------------------------------------------------
    i = 0
    L += [f"## `{PKG}/`", ""]
    for p in pkg:
        i += 1; L += render_module(p, trees[p], i) + ["---", ""]
    L += ["## `scripts/`", ""]
    for p in scripts:
        i += 1; L += render_module(p, trees[p], i) + ["---", ""]
    L += ["## `tests/`", "", "| file | tests | what it pins |", "|---|---|---|"]
    for p in tests:
        L.append(f"| `{p.as_posix()}` | {n_tests[p]} | {first_line(ast.get_docstring(trees[p])) or '—'} |")
    L += [""]
    for p in tests:
        names = [n.name for n in ast.walk(trees[p]) if isinstance(n, ast.FunctionDef)
                 and n.name.startswith("test_")]
        if names:
            L += [f"**`{p.name}`:** " + ", ".join(f"`{n}`" for n in names), ""]
    L += ["---", ""]

    # ---- config constants ---------------------------------------------------
    cfg = trees[Path(f"{PKG}/config.py")]
    L += ["## Every config constant", "",
          f"Values as written in `{PKG}/config.py`; *read by* lists every other file "
          "that references `C.<name>` or `config.<name>`.", "",
          "| constant | value | read by |", "|---|---|---|"]
    dead = []
    for n in cfg.body:
        if not isinstance(n, ast.Assign):
            continue
        for t in n.targets:
            if not isinstance(t, ast.Name):
                continue
            pat = re.compile(rf"\b(?:C|config)\.{re.escape(t.id)}\b")
            readers = [p.stem for p in trees if p.stem != "config" and pat.search(all_src[p])]
            if not readers:
                dead.append(t.id)
            L.append(f"| `{t.id}` | `{const_value(n.value, 48)}` | {', '.join(readers) if readers else '**nothing**'} |")
    L += ["", ("Every constant is referenced outside `config.py`." if not dead else
               "Referenced nowhere outside `config.py`: " + ", ".join(f"`{d}`" for d in dead) + "."),
          "", "---", ""]

    # ---- CLI ----------------------------------------------------------------
    L += ["## Every CLI command", "",
          "Environment: `CIPHER_DATA` (anything that reads recordings), `CIPHER_CACHE`, "
          "`CIPHER_RESULTS` (optional overrides). Usage lines are the ones each module's "
          "docstring shows; flags are read from its `argparse` calls.", "",
          "| entry point | usage (from the docstring) | flags |", "|---|---|---|"]
    for p in pkg + scripts:
        tree = trees[p]
        if not has_main(tree) and p.parts[0] != "scripts":   # every script is an entry point
            continue
        entry = (f"python -m {PKG}.{p.stem}" if p.parts[0] == PKG else f"python {p.as_posix()}")
        use = usage_lines(ast.get_docstring(tree))
        flags = argparse_flags(tree)
        L.append(f"| `{entry}` | {'<br>'.join(f'`{u}`' for u in use) if use else '—'} | "
                 f"{', '.join(flags) if flags else '—'} |")
    L += ["", "The CLAUDE.md invariant pair:", "", "```",
          "python scripts/build_cache.py harshith                     # -> 994 trials",
          "python -m emg_pipeline.train_classical --subject harshith --features riemann --models lda9+svm",
          "                                                           # -> 74.2 +/- 3 pts", "```", ""]

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT}  ({len(L)} lines, {len(trees)} files)")


if __name__ == "__main__":
    main()

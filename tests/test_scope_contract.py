"""Standing scope instrument for scripts/regime_ghost_audit.py.

Three defects in one class (V-303, V-304, V-306) share a cause: a name inside ``main()`` changed
meaning between the block that read it and the block that wrote it, and the failure surfaced far
from the change. This test reads the module's syntax tree instead of running it, so a collision is
reported before any receipt exists.

Rules, applied to every function in ``scripts/regime_ghost_audit.py`` (nested function bodies are
their own scope and are not descended into):

1. no nested ``def`` may share a name with a value the enclosing function loads (V-303's
   ``errors``, V-306's ``sweep``);
2. no name may be bound with two different container kinds, and no name may be both bound by a
   ``def`` and assigned a value (V-304's ``targets``, a dict that later became a list).
"""
import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
INSTRUMENT = ROOT / "scripts" / "regime_ghost_audit.py"
CONTAINERS = {"mapping": {"Dict", "DictComp"},
              "sequence": {"List", "ListComp", "Tuple", "Tuple_comp", "Set", "SetComp"}}


def own_nodes(function):
    """Nodes of one function's own scope: nested function and lambda bodies are other scopes."""
    stack = list(function.body)
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield child
                continue
            stack.append(child)


def bindings_and_loads(function):
    """Name -> binding kinds, and the set of names loaded, for one function scope."""
    kinds, loads = {}, set()
    for node in own_nodes(function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kinds.setdefault(node.name, set()).add("def")
            continue
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                loads.add(node.id)
            else:
                kinds.setdefault(node.id, set()).add("name")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    kinds.setdefault(target.id, set()).add(type(node.value).__name__)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            kinds.setdefault(name.id, set()).add("unpack")
        if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            kinds.setdefault(node.target.id, set()).add(type(node.value).__name__)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            kinds.setdefault(node.target.id, set()).add("loop")
        if isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name):
            kinds.setdefault(node.optional_vars.id, set()).add("with")
    return kinds, loads


def module_names(tree):
    """Names bound at module level: imports, defs and assignments."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        names.add(name.id)
    return names


def collisions(source):
    """Rule violations for one module source, as (function, name, rule) triples."""
    tree = ast.parse(source)
    shared = module_names(tree)
    found = []
    for function in [node for node in ast.walk(tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        kinds, loads = bindings_and_loads(function)
        for name, bound in sorted(kinds.items()):
            if "def" in bound and bound - {"def"}:
                found.append((function.name, name, "nested-def-shadows-value"))
            if name in shared and bound - {"def"}:
                found.append((function.name, name, "shadows-module-name"))
            families = {family for family in
                        ("mapping" if kind in CONTAINERS["mapping"] else
                         "sequence" if kind in CONTAINERS["sequence"] else None
                         for kind in bound) if family}
            if len(families) >= 2:
                found.append((function.name, name, "rebound-container"))
            if "def" in bound and bound - {"def"}:
                found.append((function.name, name, "def-and-value"))
    return found


class ScopeContract(unittest.TestCase):
    def test_checker_catches_the_recorded_patterns(self):
        shadow = ("def errors(rows):\n    return len(rows)\n\n"
                  "def main():\n    total = errors([1])\n    errors = 3\n    return total + errors\n")
        self.assertIn(("main", "errors", "shadows-module-name"), collisions(shadow))
        nested = "def main():\n    value = 1\n    def value():\n        return 2\n    return value\n"
        self.assertIn(("main", "value", "nested-def-shadows-value"), collisions(nested))
        rebind = "def main():\n    targets = {}\n    targets['a'] = 1\n    targets = [1, 2]\n"
        self.assertIn(("main", "targets", "rebound-container"), collisions(rebind))

    def test_instrument_positions_are_clean(self):
        self.assertEqual(collisions(INSTRUMENT.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()

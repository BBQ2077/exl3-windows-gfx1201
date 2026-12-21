"""Run selected upstream pytest files without pytest (a minimal stand-in for marks/parametrize/raises/fixtures).
Usage: runtime.py script tests/port/run_pytests.py <test_file.py> [...]   (device fixture = cuda:0)"""
import os, sys, types, contextlib, inspect, itertools, importlib.util, traceback
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)

class _Mark:
    def __getattr__(self, name):
        if name == "parametrize":
            def parametrize(names, values, **kw):
                def deco(fn):
                    fn.__dict__.setdefault("_params", []).append(([n.strip() for n in names.split(",")] if isinstance(names, str) else list(names), list(values)))
                    return fn
                return deco
            return parametrize
        def mark(*a, **kw):
            if len(a) == 1 and callable(a[0]) and not kw:
                return a[0]
            return lambda fn: fn
        return mark

class _Skip(Exception): pass

@contextlib.contextmanager
def raises(exc, match = None):
    try:
        yield
    except exc:
        return
    raise AssertionError(f"did not raise {exc}")

pytest = types.ModuleType("pytest")
pytest.mark = _Mark()
pytest.raises = raises
pytest.fixture = lambda *a, **kw: (a[0] if a and callable(a[0]) else (lambda fn: fn))
pytest.skip = lambda *a, **kw: (_ for _ in ()).throw(_Skip(a[0] if a else ""))
pytest.importorskip = lambda name, *a, **kw: importlib.import_module(name)
pytest.approx = lambda v, rel = None, abs = None: v
sys.modules["pytest"] = pytest

import torch
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream"))
FIXTURES = {"device": torch.device("cuda:0")}

passed = failed = skipped = 0
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    spec.loader.exec_module(mod)
    for name, fn in list(vars(mod).items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        sig = inspect.signature(fn)
        grids = fn.__dict__.get("_params", [])
        combos = [dict()]
        for names, values in grids:
            new = []
            for c in combos:
                for v in values:
                    v = v if isinstance(v, (tuple, list)) and len(names) > 1 else (v,)
                    new.append({**c, **dict(zip(names, v))})
            combos = new
        for c in combos:
            kw = dict(c)
            for p in sig.parameters:
                if p not in kw and p in FIXTURES:
                    kw[p] = FIXTURES[p]
            missing = [p for p in sig.parameters if p not in kw]
            label = f"{os.path.basename(path)}::{name}{c if c else ''}"
            if missing:
                print("SKIP", label, "fixtures", missing); skipped += 1; continue
            try:
                fn(**kw); passed += 1
            except _Skip as e:
                print("SKIP", label, e); skipped += 1
            except Exception as e:
                failed += 1
                print("FAIL", label, type(e).__name__, str(e)[:400])
print(f"RESULT passed={passed} failed={failed} skipped={skipped}")

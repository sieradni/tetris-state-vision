# Integration example

`read_board.py` is the smallest host program that uses the supported Python surface.
It reads one image, prints what a caller may use, and exits with the read's own reason
code.

From the checkout, with the `[train]` extra installed:

```powershell
.venv/Scripts/python.exe -m tetris_vision generate --count 1 --seed 20261202 --output runs/integration-demo
.venv/Scripts/python.exe examples/integration/read_board.py runs/integration-demo/state-<id>/image.png --checkpoint example
```

From an installed wheel, with no checkout on the import path:

```powershell
tetris-vision generate --count 1 --seed 20261202 --output runs/integration-demo
python examples/integration/read_board.py runs/integration-demo/state-<id>/image.png
```

The summary lists the decision, the reason, the four versions, the settled cells and the
size of the review worklist. `--document` prints the whole JSON document, which is the
format to store or hand to a solver adapter.

What the example does not do: it does not decide that a read is good enough, it does not
fill a refused slot and it does not convert the state for a solver. A host that wants a
solver request passes `solver_hold="available"` to `api.read` and reads the `solver`
field; every refusal reason is listed there.

Read [docs/RELEASES.md](../../docs/RELEASES.md) for the version policy and
[docs/READ_TOOL.md](../../docs/READ_TOOL.md) for the document and its reasons.

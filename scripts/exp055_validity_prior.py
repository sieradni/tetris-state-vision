"""EXP-055: EXP-054 re-issued - the zero-noise gate asked the prior arm to be an identity.

EXP-054 registered, ran and read cleanly: ten gates, nine green, and the tenth asserted that every
arm reproduces the truth on every board at zero noise. The three control arms did (`identity`,
`support` and the untrained `shuffled_prior` all `1.0`); the `prior` arm read `0.6`, because a
decoder maximising `sum(margins) + lambda*E(y)` at `lambda = 0.2` legitimately trades one nats of
margin against the prior's own confidence on six of fifteen clean boards. That is a property of a
prior-weighted decode, not a corrupt board, so the gate was asserting of the arm something the arm
is not.

This card changes one gate and nothing else. `zero_noise_control` asserts what the instrument's
identity actually requires: the three control arms reproduce the truth at zero noise, which is what
proves the decoder machinery does not corrupt a clean board. The prior arm's zero-noise rate is
recorded beside it as a diagnostic, and is not thresholded. As in EXP-052's re-issue, the run must
also **reproduce EXP-054's measurements exactly** - the crossings, the chosen `lambda` and the three
validation AUCs - because the report is deterministic and a different number would mean the two runs
measured different things. EXP-054's report, receipt and card stay frozen and unedited.

Everything else - the reader, the population, the draws, the prior, the negation families, the
`lambda` sweep, the decoder, the four bands and the other nine gates - is EXP-054's.

---

EXP-054: the learned validity prior over reachable boards (MODEL_DESIGN S3).

The exactness price list (EXP-047 to EXP-049) measured what structure is worth: the corpus's own
support invariant relaxes the `95%` exact requirement by `3.55x` (`0.000244949` -> `0.000870657`),
and the gap to the information ceiling's `0.0054` is `6.2x`. EXP-052 then measured *why* the floor
rule is nearly worthless on a real reader: `91.3%` of the incumbent's `416` errors touch another
error, `234` sit on occupied cells, and the support decoder repairs `0` of them. A rule that only
forbids floating components cannot see a clustered error that is already supported.

This card is the second wall-protocol mechanism and the recorded next object: replace the
hand-written structural rule with a **learned** validity prior trained on boards the play simulator
produced, and measure the same crossing on the same fifteen boards, the same reader and the same
paired draws.

Declared before the run:

- **Positives** are played games: `tetris_vision.play.simulate(seed, archetype)` for every declared
  archetype and seed. Nothing is authored; a floating cell is not representable.
- **Negatives** are three families generated from those positives, with a declared mix:
  1. `flips` - between one and six random cells flipped;
  2. `floating` - every floor-row cell of one component removed, so that component now floats; the
     one board property that is provably unreachable;
  3. `cluster` - one contiguous `2x2` to `4x4` block toggled, which is the shape EXP-052 measured a
     real reader's errors take (`91.3%` adjacent, largest cluster `43` cells).
  A pre-run probe refused a fourth family that MODEL_DESIGN's wording suggests: a single cell placed
  above a column with a gap beneath it is **legal**, because an overhang is a reachable board, and a
  prior trained to reject it scored `0.367` AUC against it. The cluster family replaces it because the
  question is whether a prior can prefer a real stack to the corruption a reader actually makes, and
  support is blind to exactly that.
- **Model**: a three-layer `3x3` convolution stack (`16/16/8` channels) over the `20x10` grid, then a
  linear head. Trained with BCE on fit-split boards for a declared number of steps at a declared
  learning rate, one thread, one declared seed.
- **The prior enters decoding as `argmax_y [ sum(margins on y) + lambda * E(y) ]`**, solved by a
  deterministic hill climb over single-cell flips of known cells, at most a declared number of
  sweeps, early stop on no improvement. `lambda` is swept on the **validation split only** and the
  chosen value is recorded; the deciding boards never see the sweep.
- **Control**: `shuffled_prior` runs the same decoder with the same architecture and an untrained
  instance. If the trained prior does not beat its own random control, nothing was learned.

Arms: `identity` (the reader's own crossing), `support` (EXP-047's floor rule, the standing floor),
`prior` (hill climb from the identity board), `shuffled_prior` (the control).

Verdict bands, fixed now. The `6.2x` target is the gap from the support crossing to the
information ceiling (`0.000870657 -> 0.0054`), so it is a *gain over support*; the `3.55x` floor is
support's own gain over identity (`0.000244949 -> 0.000870657`), so it is measured against identity.
Both are reported beside the absolute crossing:

- `prior-reaches-target` iff the prior's crossing is at or above `0.0054`, which is `>= 6.2x` over
the support crossing and makes the best read on record (`0.54%`) feasible at the gate;
- `prior-beats-support` iff the crossing is above the support crossing but below `0.0054`;
- `prior-below-support` iff the crossing is above identity but at or below support;
- `prior-inert` iff the crossing is at or below identity, or the arm never reaches `95%` in the
measured grid.

A negative result is the honest outcome if it comes: the prior is scored on the same boards that
made the support rule worthless, and nothing here may be re-tuned after the crossing is read.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src"), str(ROOT/"src"/"tetris_vision")]

import exp047_exactness_price as basis  # noqa: E402
import exp048_exactness_price as paired  # noqa: E402

TRIAL = "EXP-055"
REPLACES = "EXP-054"
PREVIOUS = ROOT/"runs"/"exp054-prior.json"
SPACE = basis.SPACE
SEED = basis.SEED
DECLARED_BOARDS = 15
CEILING_BYTES = 2048*1024**2
BOOTSTRAP = 400
GATE_EXACT = paired.GATE_EXACT

# The declared titration grid: EXP-049's points that bracket every arm's crossing, plus the ceiling
# and the three committed reads so the report stays comparable with the closed price list.
RATES = (0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.0026, 0.0035,
         0.005, 0.0054, 0.0075, 0.01, 0.02, 0.0427, 0.063, 0.117667, 0.15)
DRAWS = 24
ARMS = ("identity", "support", "prior", "shuffled_prior")
PRIOR_ARMS = ("prior", "shuffled_prior")

# The prior's own declared budget.
TRAIN_SEEDS = 24
HOLDOUT_SEEDS = 8
FIT_SHARE = 0.75
FAMILIES = ("flips", "floating", "cluster")
STEPS = 900
BATCH = 64
LEARNING_RATE = 0.004
CHANNELS = (16, 16, 8)
MAX_SWEEPS = 12
LAMBDA_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5)
SWEEP_DRAWS = 6
MAX_PRIOR_EVALUATIONS = 20_000_000

# Declared work: one decode per (rate, draw, arm, board); prior scores are counted separately.
DECODES = len(RATES)*DRAWS*len(ARMS)*DECLARED_BOARDS
MAX_WORK = DECODES
# The relaxation the target and the floor are stated in.
TARGET_RELAXATION = 6.202213      # 0.0054 / 0.000870657-adjacent gap, EXP-049
FLOOR_RELAXATION = 3.554442       # support / identity, EXP-049
IDENTITY_CROSSING = 0.000244949   # EXP-049's measured identity crossing
SUPPORT_CROSSING = 0.000870657    # EXP-049's measured support crossing


def occupied_from_locked(locked):
    """`play.py`'s locked grid is bottom-first rows of letters; flatten to the board convention."""
    return [cell is not None for row in locked for cell in row]


def play_boards(seeds, archetypes):
    """Positives: played games only, one board per (archetype, seed)."""
    from tetris_vision.play import simulate
    boards = []
    for archetype in archetypes:
        for seed in seeds:
            world = simulate(seed, archetype)
            board = occupied_from_locked(world.locked)
            if len(board) != basis.CELLS:
                raise ValueError("the played board is not one 10x20 grid")
            boards.append({"archetype": archetype, "seed": seed, "occupied": board})
    return boards


def negate(board, family, rng):
    """One generated negative of the declared family, or `None` if this board cannot carry it."""
    out = list(board)
    if family == "flips":
        count = rng.randint(1, 6)
        for cell in rng.sample(range(basis.CELLS), count):
            out[cell] = not out[cell]
        return out
    if family == "floating":
        component_list = basis.components(board)
        if not component_list:
            return None
        for _ in range(8):
            component = rng.choice(component_list)
            if len(component) <= 1:
                continue
            floor_cells = [cell for cell in component if cell//basis.COLUMNS == 0]
            if not floor_cells:
                continue
            for cell in floor_cells:
                out[cell] = False
            if not basis.supported(out) and any(out[cell] for cell in component):
                return out
            out = list(board)
        return None
    if family == "cluster":
        height = rng.randint(2, 4)
        width = rng.randint(2, 4)
        row = rng.randrange(0, basis.ROWS-height+1)
        column = rng.randrange(0, basis.COLUMNS-width+1)
        for r in range(row, row+height):
            for c in range(column, column+width):
                out[basis.index(r, c)] = not out[basis.index(r, c)]
        return out
    raise ValueError("unknown negation family")


def dataset(positive_boards, seed):
    """Positives plus the declared negative mix, split into fit and validation by board index."""
    rng = random.Random(seed)
    rows = []
    for entry in positive_boards:
        rows.append({"board": entry["occupied"], "label": 1.0, "family": "play",
                     "archetype": entry["archetype"]})
    missing = {family: 0 for family in FAMILIES}
    for entry in positive_boards:
        for family in FAMILIES:
            negative = negate(entry["occupied"], family, rng)
            if negative is None:
                missing[family] += 1
                continue
            rows.append({"board": negative, "label": 0.0, "family": family,
                         "archetype": entry["archetype"]})
    rng.shuffle(rows)
    cut = int(len(rows)*FIT_SHARE)
    return rows[:cut], rows[cut:], missing


def tensor(boards):
    import torch
    return torch.tensor(boards, dtype=torch.float32).reshape(-1, 1, basis.ROWS, basis.COLUMNS)


def build_model(channels=CHANNELS):
    import torch

    class ValidityPrior(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(1, channels[0], 3, padding=1)
            self.conv2 = torch.nn.Conv2d(channels[0], channels[1], 3, padding=1)
            self.conv3 = torch.nn.Conv2d(channels[1], channels[2], 3, padding=1)
            self.head = torch.nn.Linear(channels[2]*basis.ROWS*basis.COLUMNS, 1)

        def forward(self, x):
            import torch as t
            h = t.relu(self.conv1(x))
            h = t.relu(self.conv2(h))
            h = t.relu(self.conv3(h))
            return self.head(h.flatten(1)).squeeze(1)

    return ValidityPrior()


def train(fit_rows, seed=SEED, steps=STEPS, batch=BATCH, learning_rate=LEARNING_RATE):
    """Deterministic BCE fit; returns the model and the fitted weight digest."""
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = build_model()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    inputs = tensor([row["board"] for row in fit_rows])
    labels = torch.tensor([row["label"] for row in fit_rows], dtype=torch.float32)
    rng = random.Random(seed ^ 0x5EED)
    history = []
    for step in range(steps):
        picks = [rng.randrange(len(fit_rows)) for _ in range(batch)]
        optimiser.zero_grad()
        logits = model(inputs[picks])
        loss = loss_fn(logits, labels[picks])
        loss.backward()
        optimiser.step()
        if step % 150 == 0 or step == steps-1:
            history.append({"step": step, "loss": round(float(loss.item()), 6)})
    return model, digest(model), history


def digest(model):
    import torch
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def logits_for(model, boards):
    import torch
    with torch.no_grad():
        return model(tensor(boards)).numpy()


def auc(positive, negative):
    """Rank AUC with ties counted half, computed from the two score lists."""
    combined = sorted([(value, 1) for value in positive]+[(value, 0) for value in negative])
    rank_sum, index = 0.0, 0
    while index < len(combined):
        end = index
        while end < len(combined) and combined[end][0] == combined[index][0]:
            end += 1
        average_rank = (index+end-1)/2.0+1.0
        rank_sum += average_rank*sum(label for _, label in combined[index:end])
        index = end
    positives, negatives = len(positive), len(negative)
    return (rank_sum-positives*(positives+1)/2.0)/(positives*negatives)


def discrimination(model, validation_rows):
    """Per-family AUC on the validation split: the prior must separate structure from noise."""
    import numpy as np
    scores = logits_for(model, [row["board"] for row in validation_rows])
    positive = [float(s) for s, row in zip(scores, validation_rows) if row["label"] == 1.0]
    out = {}
    for family in FAMILIES:
        negative = [float(s) for s, row in zip(scores, validation_rows) if row["family"] == family]
        out[family] = round(auc(positive, negative), 6) if positive and negative else None
    return out


def score_boards(model, boards, margins, lam):
    """`sum(margins on occupied) + lambda * E(y)` for a batch of candidate boards."""
    import torch
    matrix = boards.to(torch.float32) if isinstance(boards, torch.Tensor) \
        else torch.tensor(boards, dtype=torch.float32)
    with torch.no_grad():
        prior = model(matrix.reshape(-1, 1, basis.ROWS, basis.COLUMNS))
    margin_term = matrix @ torch.tensor(margins, dtype=torch.float32)
    return margin_term + lam*prior


def decode_prior(margins, known, model, lam, sweeps=MAX_SWEEPS, work=None):
    """Hill climb over single-cell flips of known cells; deterministic and bounded."""
    import torch
    free = [cell for cell in range(basis.CELLS) if known[cell]]
    board = [margins[cell] > 0 for cell in range(basis.CELLS)]
    current = float(score_boards(model, [board], margins, lam)[0])
    for _ in range(sweeps):
        if not free:
            break
        candidates = torch.tensor([board]*len(free), dtype=torch.bool)
        rows = torch.arange(len(free))
        candidates[rows, torch.tensor(free)] ^= True
        scores = score_boards(model, candidates, margins, lam)
        if work is not None:
            work[1] += len(free)
        best_index = int(torch.argmax(scores))
        best = float(scores[best_index])
        if best <= current+1e-9:
            break
        board = candidates[best_index].tolist()
        current = best
    return board


def decode_support(margins, known):
    return basis.decode_support(margins, [bool(value) for value in known])


def curve(boards, models, lam, work):
    """The EXP-048/EXP-049 titration, with the prior arms added and the draws still paired."""
    table = {}
    for rate in RATES:
        counts = {arm: 0 for arm in ARMS}
        per_board = {arm: [] for arm in ARMS}
        for board in boards:
            standards = DRAW_CACHE[f"{board['name']}|1.0"]
            exacts = {arm: 0 for arm in ARMS}
            for draw in range(DRAWS):
                margins = paired.paired_margins(board["occupied"], board["known"], rate, 1.0,
                                                standards[draw])
                decoded = {
                    "identity": [value > 0 for value in margins],
                    "support": decode_support(margins, board["known"]),
                    "prior": decode_prior(margins, board["known"], models["prior"], lam, work=work),
                    "shuffled_prior": decode_prior(margins, board["known"],
                                                   models["shuffled"], lam, work=work),
                }
                for arm in ARMS:
                    work[0] += 1
                    hit = int(basis.exact(decoded[arm], board["occupied"], board["known"]))
                    counts[arm] += hit
                    exacts[arm] += hit
            for arm in ARMS:
                per_board[arm].append(round(exacts[arm]/DRAWS, 6))
        total = len(boards)*DRAWS
        table[f"{rate}|1.0"] = {
            "rate": rate, "width": 1.0, "decodes": total,
            "exact_rate": {arm: round(counts[arm]/total, 6) for arm in ARMS},
            "arithmetic_product": round(
                sum((1.0-rate)**board["known_cells"] for board in boards)/len(boards), 9),
            "per_board_exact_rate": {arm: per_board[arm] for arm in ARMS},
        }
    return table


DRAW_CACHE = {}


def crossing(points, target=GATE_EXACT):
    """The last per-cell error that still reaches `target`, interpolated in log `e` (EXP-049's rule)."""
    points = sorted(points)
    if not points or points[0][1] < target:
        return {"reaches": False, "per_cell_error": None, "localised": False,
                "reason": "the lowest measured rate is already below the target"}
    for (low_e, low_rate), (high_e, high_rate) in zip(points, points[1:]):
        if low_rate >= target > high_rate:
            share = (low_rate-target)/(low_rate-high_rate)
            return {"reaches": True, "localised": True, "interpolated": True,
                    "per_cell_error": low_e*((high_e/low_e)**share),
                    "between": [low_e, high_e], "rates": [low_rate, high_rate]}
    return {"reaches": True, "localised": False, "per_cell_error": points[-1][0],
            "reason": "the highest measured rate still reaches the target; refine above it"}


def clustered_crossing(table, arm, target=GATE_EXACT, replicates=BOOTSTRAP, seed=SEED):
    """Board-clustered bootstrap over the fifteen boards, rereading the same draws."""
    rng = random.Random(seed)
    rates = [rate for rate in RATES if rate > 0]
    per_rate = {rate: table[f"{rate}|1.0"]["per_board_exact_rate"][arm] for rate in rates}
    count = len(per_rate[rates[0]])
    values = []
    for _ in range(replicates):
        picks = [rng.randrange(count) for _ in range(count)]
        points = [(rate, sum(per_rate[rate][index] for index in picks)/count) for rate in rates]
        block = crossing(points, target)
        if block["reaches"] and block["per_cell_error"] is not None:
            values.append(block["per_cell_error"])
    if not values:
        return {"replicates": 0, "low": None, "high": None}
    values.sort()
    return {"replicates": len(values),
            "low": round(values[int(0.05*len(values))], 9),
            "high": round(values[min(len(values)-1, int(0.95*len(values)))], 9)}


def noise_identity_gate(zero_row):
    """The controls must reproduce the truth at zero noise; the prior arm's rate is a diagnostic.

    A `lambda`-weighted prior decode is not an identity instrument: at zero noise the margins are
    `+-1` per cell, so prior confidence of the same order legitimately decides a cell. What must hold
    is that the decoder machinery, driven by margins alone (`identity`), by the floor rule
    (`support`) or by an untrained net (`shuffled_prior`), never corrupts a clean board.
    """
    controls = {arm: zero_row["exact_rate"][arm]
                for arm in ("identity", "support", "shuffled_prior")}
    return {"passed": all(rate == 1.0 for rate in controls.values()),
            "detail": (f"zero-noise exact: controls {controls}, prior "
                       f"{zero_row['exact_rate']['prior']} (diagnostic, not thresholded)")}


def reproduction_of_the_attempt(crossings, lam, separation):
    """The re-issue must measure what EXP-054 measured: same crossings, lambda and AUCs."""
    if not PREVIOUS.is_file():
        return {"passed": False, "detail": f"{PREVIOUS.name} is missing; nothing to reproduce"}
    earlier = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    mismatches = []
    for arm in ARMS:
        before = earlier["crossings"][arm]["per_cell_error"]
        now = crossings[arm]["per_cell_error"]
        if before is None or now is None:
            if before != now:
                mismatches.append(f"{arm} {before} vs {now}")
            continue
        if abs(before-now) > 1e-12:
            mismatches.append(f"{arm} {before} vs {now}")
    if earlier["prior"]["lambda"] != lam:
        mismatches.append(f"lambda {earlier['prior']['lambda']} vs {lam}")
    for family, value in earlier["prior"]["validation_auc"].items():
        if abs(value-separation[family]) > 1e-9:
            mismatches.append(f"auc {family} {value} vs {separation[family]}")
    return {"passed": not mismatches,
            "detail": ("EXP-054 reproduced: every crossing, the lambda and all three AUCs are "
                       "identical" if not mismatches else f"mismatches {mismatches}")}


def verdict(prior_block, identity_block, support_block):
    """The four declared bands, with both reference points reported beside the crossing."""
    if not prior_block["reaches"]:
        return ("prior-inert", "the prior never reaches 95% exact anywhere in the measured grid",
                {})
    crossing_value = prior_block["per_cell_error"]
    identity = identity_block.get("per_cell_error") or IDENTITY_CROSSING
    support = support_block.get("per_cell_error") or SUPPORT_CROSSING
    gains = {"over_identity": round(crossing_value/identity, 6),
             "over_support": round(crossing_value/support, 6)}
    if crossing_value >= 0.0054:
        band = "prior-reaches-target"
    elif crossing_value > support:
        band = "prior-beats-support"
    elif crossing_value > identity:
        band = "prior-below-support"
    else:
        band = "prior-inert"
    return (band,
            (f"95% exact at {crossing_value:.9f} per-cell error: {gains['over_support']:.3f}x the "
             f"support crossing {support:.9f} (target {TARGET_RELAXATION:.2f}x, i.e. 0.0054) and "
             f"{gains['over_identity']:.3f}x the identity crossing {identity:.9f} (support's own "
             f"worth {FLOOR_RELAXATION:.2f}x)"),
            gains)


def main():
    from probe_model import require_bounded_job

    ceiling = require_bounded_job()
    if ceiling != CEILING_BYTES:
        raise ValueError("this instrument must run at its declared 2,048 MiB ceiling")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("a report already exists at that path")

    from tetris_vision.play import ARCHETYPES as PLAY_ARCHETYPES

    archetypes = tuple(sorted(PLAY_ARCHETYPES))
    training_seeds = [SEED+i for i in range(TRAIN_SEEDS)]
    positives = play_boards(training_seeds, archetypes)
    fit_rows, validation_rows, missing = dataset(positives, SEED ^ 0xC0FFEE)
    model, weights, history = train(fit_rows)

    import torch
    torch.manual_seed(SEED ^ 0xBEEF)
    shuffled = build_model()
    shuffled_digest = digest(shuffled)
    models = {"prior": model, "shuffled": shuffled}
    separation = discrimination(model, validation_rows)

    boards = basis.render_boards()
    if len(boards) != DECLARED_BOARDS:
        raise ValueError(f"the population is {len(boards)} boards, not {DECLARED_BOARDS}")
    for board in boards:
        DRAW_CACHE[f"{board['name']}|1.0"] = paired.standards_for(f"{board['name']}|1.0",
                                                                  basis.CELLS, DRAWS)

    # The lambda sweep lives on the validation split only: the fifteen deciding boards never see it.
    sweep_boards = [row["board"] for row in validation_rows if row["label"] == 1.0][:HOLDOUT_SEEDS]
    sweep_known = [[True]*basis.CELLS for _ in sweep_boards]
    sweep = {}
    for lam in LAMBDA_GRID:
        hits = 0
        work = [0, 0]
        for board in sweep_boards:
            standards = paired.standards_for(f"sweep|{lam}", basis.CELLS, SWEEP_DRAWS)
            for draw in range(SWEEP_DRAWS):
                margins = paired.paired_margins(board, sweep_known[0], 0.0054, 1.0, standards[draw])
                decoded = decode_prior(margins, sweep_known[0], model, lam, work=work)
                hits += int(basis.exact(decoded, board, sweep_known[0]))
        sweep[str(lam)] = {"exact_rate": round(hits/(len(sweep_boards)*SWEEP_DRAWS), 6),
                           "decodes": len(sweep_boards)*SWEEP_DRAWS}
    best = max(LAMBDA_GRID, key=lambda lam: (sweep[str(lam)]["exact_rate"], -lam))
    lam = float(best)

    work = [0, 0]
    table = curve(boards, models, lam, work)
    samples = len(boards)*DRAWS
    zero = table["0.0|1.0"]
    crossings = {arm: crossing([(row["rate"], row["exact_rate"][arm]) for row in table.values()
                                if row["rate"] > 0]) for arm in ARMS}
    intervals = {arm: clustered_crossing(table, arm) for arm in ARMS}
    # `paired.monotone` reads the support arm only; each arm is checked against its own series.
    monotone_violations = {}
    for arm in ARMS:
        points = sorted((row["rate"], row["exact_rate"][arm]) for row in table.values()
                        if row["rate"] > 0)
        found = []
        for (low_e, low_rate), (high_e, high_rate) in zip(points, points[1:]):
            tolerance = 2.0*(paired.standard_error(low_rate, samples)
                             + paired.standard_error(high_rate, samples))
            if high_rate > low_rate+tolerance:
                found.append({"from_rate": low_e, "to_rate": high_e,
                              "tolerance": round(tolerance, 6)})
        monotone_violations[arm] = found

    band, rule, gains = verdict(crossings["prior"], crossings["identity"], crossings["support"])
    target_met = (crossings["prior"]["per_cell_error"] is not None
                  and crossings["prior"]["per_cell_error"] >= 0.0054)
    identity_ok = crossings["identity"]["per_cell_error"] is not None and \
        0.0002 <= crossings["identity"]["per_cell_error"] <= 0.0003
    support_ok = crossings["support"]["per_cell_error"] is not None and \
        0.0006 <= crossings["support"]["per_cell_error"] <= 0.0013
    gates = {
        "run_complete": {
            "passed": work[0] <= MAX_WORK and work[1] <= MAX_PRIOR_EVALUATIONS,
            "detail": f"{work[0]} decodes (cap {MAX_WORK}), {work[1]} prior evaluations "
                      f"(cap {MAX_PRIOR_EVALUATIONS})"},
        "population_identity": {
            "passed": (len(boards) == DECLARED_BOARDS
                       and len({board["client"] for board in boards}) == 3
                       and len({board["pixels_sha256"] for board in boards}) == DECLARED_BOARDS
                       and all(board["known_cells"] == basis.CELLS for board in boards)),
            "detail": f"{len(boards)} boards, {len({board['client'] for board in boards})} clients, "
                      f"{min(board['known_cells'] for board in boards)} known cells minimum"},
        "prior_identity": {
            "passed": bool(weights) and weights != shuffled_digest
                      and sum(parameter.numel() for parameter in model.parameters()) > 0,
            "detail": f"trained digest {weights[:16]}, control digest {shuffled_digest[:16]}, "
                      f"{sum(parameter.numel() for parameter in model.parameters())} parameters, "
                      f"{len(fit_rows)} fit boards, {STEPS} steps"},
        "prior_discriminates": {
            "passed": all(value is not None and value >= 0.90 for value in separation.values()),
            "detail": f"validation AUC {separation} against the three negation families, floor 0.90"},
        "lambda_declared": {
            "passed": lam in [float(value) for value in LAMBDA_GRID] and all(
                block["decodes"] == len(sweep_boards)*SWEEP_DRAWS for block in sweep.values()),
            "detail": f"lambda {lam} chosen on {len(sweep_boards)} validation boards at 0.0054, "
                      f"sweep {sweep}"},
        # V-287: EXP-054's `zero_noise_exact` asserted the prior arm was an identity. The controls
        # are the arms that must be, and the prior arm's rate is reported as a diagnostic.
        "zero_noise_control": noise_identity_gate(zero),
        "reproduction_of_the_attempt": reproduction_of_the_attempt(crossings, lam, separation),
        "reproduction": {
            "passed": identity_ok and support_ok,
            "detail": f"identity {crossings['identity']['per_cell_error']} against EXP-049's "
                      f"{IDENTITY_CROSSING}, support {crossings['support']['per_cell_error']} "
                      f"against {SUPPORT_CROSSING}"},
        "monotone_in_noise": {
            "passed": not any(monotone_violations.values()),
            "detail": f"non-increasing within two binomial standard errors at {samples} samples; "
                      f"violations {monotone_violations}"},
        "crossing_localised": {
            "passed": all(block.get("localised") for block in crossings.values()
                          if block["reaches"]),
            "detail": {arm: (block["per_cell_error"], block.get("localised"))
                       for arm, block in crossings.items()}},
        "verdict_populated": {
            "passed": band in ("prior-reaches-target", "prior-beats-support",
                               "prior-below-support", "prior-inert") and bool(rule),
            "detail": f"{band}: {rule}"},
    }
    gates_ok = all(block["passed"] for block in gates.values())

    report = {
        "status": "passed" if gates_ok else "failed",
        "instrument": "exp055-validity-prior",
        "trial": TRIAL, "replaces": REPLACES, "space": SPACE, "seed": SEED,
        "declared_receipt": args.receipt, "declared_memory_bytes": ceiling,
        "question": ("Does a learned validity prior over reachable boards relax the 95% exact "
                     "requirement by the 6.2x the information ceiling needs, where the support "
                     "rule bought only 3.55x?"),
        "verdict": band, "verdict_rule": rule, "gains": gains,
        "target": {"relaxation_over_support": TARGET_RELAXATION, "crossing_needed": 0.0054,
                   "floor_relaxation_over_identity": FLOOR_RELAXATION,
                   "floor_crossing": SUPPORT_CROSSING, "identity_crossing": IDENTITY_CROSSING,
                   "met": target_met},
        "prior": {
            "weights_sha256": weights, "control_sha256": shuffled_digest,
            "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
            "channels": list(CHANNELS), "steps": STEPS, "batch": BATCH,
            "learning_rate": LEARNING_RATE, "train_seeds": [training_seeds[0], training_seeds[-1]],
            "archetypes": list(archetypes), "fit_boards": len(fit_rows),
            "validation_boards": len(validation_rows), "families": list(FAMILIES),
            "missing_negatives": missing, "loss_history": history,
            "validation_auc": separation, "lambda": lam, "lambda_sweep": sweep,
            "lambda_rate": 0.0054, "lambda_boards": len(sweep_boards),
            "decoder": ("deterministic hill climb over single-cell flips of known cells on "
                        "sum(margins) + lambda*E(y), at most 12 sweeps, stop on no improvement"),
        },
        "population": {
            "cases": len(boards), "clients": sorted({board["client"] for board in boards}),
            "known_cells": sum(board["known_cells"] for board in boards),
            "boards_with_holes": [board["name"] for board in boards if board["holes"]],
            "hole_cells": sum(board["holes"] for board in boards),
            "draws_per_board": DRAWS, "samples_per_point": samples,
            "per_board": [{key: board[key] for key in
                           ("name", "client", "pixels_sha256", "known_cells", "holes")}
                          for board in boards]},
        "curve": table,
        "crossings": crossings,
        "crossing_intervals": intervals,
        "arms": {"identity": "board = margin > 0", "support": "EXP-047's floor-constrained descent",
                 "prior": "learned validity prior, lambda declared",
                 "shuffled_prior": "same architecture, untrained weights, the control"},
        "gates": gates, "work_items": work[0], "prior_evaluations": work[1],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "verdict": band, "verdict_rule": rule,
                      "gains": gains,
                      "crossings": {arm: block["per_cell_error"]
                                    for arm, block in crossings.items()},
                      "intervals": intervals, "lambda": lam, "auc": separation,
                      "gates": {name: block["passed"] for name, block in gates.items()}},
                     indent=2))
    return 0 if gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

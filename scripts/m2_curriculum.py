"""Explicit data-policy routing for source-frozen streaming and fixed-fit studies.

The fixed drawings have no stochastic data seed. The trainer's seed still binds
model initialization/recovery. No model inputs or targets are constructed here.
"""
import hashlib
import json
import struct

from m2_interleaved_order import POLICY as INTERLEAVED, distinct_groups as interleaved_groups, interleaved_spec
from m2_positive_control_data import sample_control
from m2_stream_data import StreamCase, sample_case
from tetris_vision.losses import READ_CELL_FLOOR_PX

# `v4` is the screenshot-first baseline space and `v4b` the admitted population of EXP-015; both are
# opt-in by name, so every existing v3/v2 recipe keeps its pixels and its identity.
CORPORA = ("v3", "v2", "v4", "v4b", "v4a", "v4r", "v4m")
V4_CORPORA = ("v4", "v4b", "v4a", "v4r", "v4m")
# EXP-023's adaptation corpus: the *training* stream draws the development split's own clients at
# a declared group offset past every group the read enumerates, so the arm sees those clients'
# appearance without training on any board the read scores.  Probes and evaluations keep their
# own split, so the diagnostic development read stays the read population.
ADAPT_CORPUS = "v4a"
ADAPT_GROUP_OFFSET = 64
# EXP-024's corpus: the v4b admitted space and the ordinary training split, with each
# drawing's inks drawn from the whole admitted pool instead of the drawing client's palette.
RANDOM_INK_CORPUS = "v4r"
# EXP-026's corpus: the same space and split, with the declared mixed ink axis - a seeded
# half of the drawings keep the drawing client's own ink, the other half draw the pool.
MIXED_INK_CORPUS = "v4m"
KEEP_CLIENT_INK = 0.5
STREAM = "stream-v1"
ALL_CLASS = "all-class-fit-v1"
FIT_POLICIES = (ALL_CLASS, INTERLEAVED)
POLICIES = (STREAM, *FIT_POLICIES)


def validate_curriculum(curriculum, component_capacity=0):
    if type(curriculum) is not str or curriculum not in POLICIES:
        raise ValueError("explicit supported curriculum required")
    if type(component_capacity) is not int or component_capacity != 0 and not 10 <= component_capacity <= 64:
        raise ValueError("component capacity must be0 or10..64")
    if curriculum in FIT_POLICIES and component_capacity:
        raise ValueError("all-class fit is a capacity0 diagnostic")


def _v4_case(group, view, split, seed, *, corpus, holdout_policy, profile_square=False, max_side=512,
             native_capture=False):
    """Route a split-local group of the stream curriculum into the v4 group space.

    ``sample_case_v4`` takes the *global* group index (it validates the split block itself), so the
    curriculum's local index is offset into that split's block.  ``profile_square`` is the shared
    resource-profile semantic: the first training drawing is centred on a ``max_side`` square so the
    two characterized optimizer steps see exactly ``max_side**2`` input pixels, which is what the
    resource admission checks.  Every other split and slot draws at its client's own capture side.

    Every import is taken from ``m2_stream_v4``'s own namespace rather than by bare module name:
    the trainer re-executes from a frozen archive whose ``sys.path`` holds the package (``code`` and
    ``code/scripts``), so ``holdout_v4`` is ``tetris_vision.holdout_v4`` there and a bare import
    raises ``ModuleNotFoundError`` inside the job (V-228).  ``m2_stream_v4`` already re-exports both
    split-group helpers, so routing through it is correct on both layouts.
    """
    from m2_stream_v4 import holdout_v4, sample_case_v4, split_groups

    admitted = corpus in ("v4b", ADAPT_CORPUS, RANDOM_INK_CORPUS, MIXED_INK_CORPUS)
    module = holdout_v4 if admitted else __import__("m2_stream_v4")
    start = module.split_groups(split)[0] if admitted else split_groups(split)[0]
    sample_split = split
    ink_pool = None
    keep_client_ink = 0.0
    if corpus in (RANDOM_INK_CORPUS, MIXED_INK_CORPUS):
        from m2_stream_v4 import admitted_ink_pool
        ink_pool = admitted_ink_pool()
        keep_client_ink = KEEP_CLIENT_INK if corpus == MIXED_INK_CORPUS else 0.0
    if corpus == ADAPT_CORPUS and split == "training":
        sample_split = "development"
        start = module.split_groups("development")[0] + ADAPT_GROUP_OFFSET
    case = sample_case_v4(start + group, view, sample_split, seed,
                          holdout_policy=holdout_policy,
                          space="v4b" if admitted else "v4",
                          profile_square=profile_square if corpus != ADAPT_CORPUS else False,
                          square_side=max_side, ink_pool=ink_pool,
                          keep_client_ink=keep_client_ink, native_capture=native_capture)
    if corpus in (RANDOM_INK_CORPUS, MIXED_INK_CORPUS):
        case.record["corpus"] = corpus
    if corpus != ADAPT_CORPUS:
        return case
    # The recipe records the split and offset the arm actually drew, so the ledger, the read's
    # adaptation gate and the card compare them without trusting the command line.
    case.record["corpus"] = ADAPT_CORPUS
    case.record["adaptation"] = {"source_split": sample_split,
                                 "group_offset": ADAPT_GROUP_OFFSET if split == "training" else 0}
    if profile_square:
        # The resource profile keeps its declared square step: the adaptation drawing is centred
        # on the square canvas and the record's pixel identity follows the image that is trained.
        from m2_stream_v3 import _square_capture
        image, state = _square_capture(case.frame.image, case.frame.state, max_side)
        case.frame.image, case.frame.state = image, state
        case.record["profile_square"] = True
        case.record["image_size"] = list(image.size)
        case.record["image_pixels_sha256"] = hashlib.sha256(
            struct.pack("<II", *image.size) + image.mode.encode()
            + image.tobytes()).hexdigest()
    return case


def training_spec(step, curriculum=STREAM, *, profile_square=False):
    validate_curriculum(curriculum)
    if type(step) is not int or not 1 <= step <= 4096 or type(profile_square) is not bool:
        raise ValueError("finite global step1..4096 and boolean profile flag required")
    if profile_square:
        if step > 2:
            raise ValueError("square profile has only two updates")
        return 0, 0
    if curriculum == INTERLEAVED:
        return interleaved_spec(step)
    return (((step - 1) // 2) % 16, (step - 1) % 2) if curriculum == ALL_CLASS else ((step - 1) // 3, (step - 1) % 3)


def probe_specs(split, groups, curriculum=STREAM):
    validate_curriculum(curriculum)
    if split not in ("training", "development") or type(groups) is not int or not 1 <= groups <= 12:
        raise ValueError("explicit probe split and groups1..12 required")
    return tuple((group, view) for group in range(16 if split == "training" and curriculum in FIT_POLICIES else groups)
                 for view in range(2 if split == "training" and curriculum in FIT_POLICIES else 3))


def sample_for(group, view, split, seed, *, curriculum=STREAM, component_capacity=0, profile_square=False, max_side=512, corpus="v2", holdout_policy="v3", native_capture=False):
    validate_curriculum(curriculum, component_capacity)
    if split not in ("training", "development") or type(seed) is not int or not 0 <= seed <= 2**31 - 1 or type(profile_square) is not bool:
        raise ValueError("explicit split, finite seed and boolean profile flag required")
    if corpus not in CORPORA:
        raise ValueError("explicit corpus v3/v2 required")
    if curriculum in FIT_POLICIES and split == "training":
        if profile_square and (group, view) != (0, 0):
            raise ValueError("fit resource profile must use its first full-square drawing")
        case = sample_control(group, view)
        return StreamCase(case.frame, {**case.record, "curriculum": curriculum, "profile_square": profile_square})
    if corpus in V4_CORPORA:
        return _v4_case(group, view, split, seed, corpus=corpus, holdout_policy=holdout_policy,
                        profile_square=profile_square, max_side=max_side,
                        native_capture=native_capture)
    if corpus == "v3":
        from m2_stream_v3 import sample_case_v3
        return sample_case_v3(group, view, split, seed, profile_square=profile_square,
                              final_capture=bool(component_capacity), max_side=max_side,
                              holdout_policy=holdout_policy)
    return sample_case(group, view, split, seed, profile_square=profile_square, final_capture=bool(component_capacity), max_side=max_side)


# A v4 drawing whose cell band is below the reader's own floor labels no cell at all, so it teaches
# nothing and the trainer refuses it (V-236).  The mapping from a global step to a case therefore
# admits only readable drawings: a refused position advances to the next one, bounded so a broken
# sampler fails loudly instead of walking the stream.  Positions before the first refusal are
# unchanged, which is what keeps this a population correction and not a new data recipe.
MAX_TRAINING_SKIPS = 64


def training_case(step, seed, *, curriculum=STREAM, component_capacity=0, profile_square=False, max_side=512, corpus="v2", native_capture=False):
    position = step
    for _ in range(MAX_TRAINING_SKIPS + 1):
        group, view = training_spec(position, curriculum, profile_square=profile_square)
        case = sample_for(group, view, "training", seed, curriculum=curriculum,
                          component_capacity=component_capacity, profile_square=profile_square,
                          max_side=max_side, corpus=corpus, native_capture=native_capture)
        if corpus not in V4_CORPORA or profile_square:
            return case
        band = case.record.get("appearance", {}).get("effective_cell")
        if type(band) not in (int, float) or band != band:
            raise ValueError("v4 training record has no measured cell band")
        if band >= READ_CELL_FLOOR_PX:
            return case
        position += 1
        if position > 4096:
            raise ValueError("training admission walk left the finite step domain")
    raise ValueError("training admission skipped more than 64 drawings")


def distinct_training_groups(completed, curriculum=STREAM, *, profile_square=False):
    validate_curriculum(curriculum)
    if type(completed) is not int or not 0 <= completed <= 4096:
        raise ValueError("completed cursor0..4096 required")
    if type(profile_square) is not bool or profile_square and completed > 2:
        raise ValueError("boolean profile flag and at most two square updates required")
    if profile_square:
        return int(completed > 0)
    if curriculum == INTERLEAVED:
        return interleaved_groups(completed)
    return min(16, (completed + 1) // 2) if curriculum == ALL_CLASS else (completed + 2) // 3


def replay_case(record, *, split, curriculum=STREAM, component_capacity=0, max_side=512, corpus="v2", holdout_policy="v3"):
    """Verify a complete serialized recipe; callers separately bind global order."""
    validate_curriculum(curriculum, component_capacity)
    if corpus not in CORPORA:
        raise ValueError("explicit corpus v3/v2 required")
    if type(record) is not dict:
        raise ValueError("serialized recipe object required")
    # A recipe made under a declared holdout policy names it; the record is authoritative.
    policy = record.get("holdout_policy", holdout_policy)
    try:
        if curriculum in FIT_POLICIES and split == "training":
            if record.get("curriculum") != curriculum or record.get("split") != "fit":
                raise ValueError("fit recipe identity differs")
            case = sample_for(record["index"], record["view"], split, 0, curriculum=curriculum,
                              component_capacity=component_capacity, profile_square=record["profile_square"], max_side=max_side, corpus=corpus, holdout_policy=policy)
        else:
            expected_split = ("development"
                              if corpus == ADAPT_CORPUS and split == "training" else split)
            if record.get("split") != expected_split or "curriculum" in record:
                raise ValueError("stream recipe identity differs")
            if (record.get("corpus", "v2") != corpus):
                raise ValueError("stream recipe corpus differs")
            case = sample_for(record["group_index"], record["view"], split, record["base_seed"], curriculum=curriculum,
                              component_capacity=component_capacity, profile_square=record.get("profile_square", False), max_side=max_side, corpus=corpus, holdout_policy=policy)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("invalid serialized curriculum recipe") from error
    if json.loads(json.dumps(case.record)) != record:
        raise ValueError("recipe/pixel/state identity differs from replay")
    return case

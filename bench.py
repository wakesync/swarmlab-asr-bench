from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from collections.abc import Generator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

_PACK_DIR = Path(__file__).resolve().parent

import ast, operator, random, re, secrets, time, warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

PACK_ID = "asr-turn-taking-pack-v1"

DEFAULT_TASK_ID = "train_joint_turn_policy_0"

FAMILY_TARGET_FILENAMES: dict[str, str] = {
    "streaming_vad": "target_streaming_vad.py",
    "eot_endpointing": "target_eot_endpointing.py",
    "bargein_backchannel": "target_bargein_backchannel.py",
    "joint_turn_policy": "target.py",
}

def target_filename_for_family(family: str) -> str:
    """Return the pack-local editable baseline target filename for a task family."""
    filename = FAMILY_TARGET_FILENAMES.get(family)
    if filename is None:
        raise ValueError(f"unknown family: {family}")
    return filename

_NICHE_LATENCY_LABELS: tuple[str, str, str] = ("fast", "mid", "slow")

_NICHE_FIR_LABELS: tuple[str, str, str] = ("zero", "low", "edge")

MAX_CANDIDATE_BYTES = 2048

FRAME_MS = 20

MAX_OPS = 128

Frame = tuple[int, int, int, int]

Action = tuple[bool, bool, int]

Seeds = tuple[int, int]

State = tuple[int, int, int, int]

@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    split: str
    speakers: tuple[int, int]
    variant: int

    @property
    def canonical_id(self) -> str:
        return f"{PACK_ID}:{self.task_id}"

    @property
    def never_train(self) -> bool:
        return False

@dataclass(frozen=True)
class Episode:
    frames: tuple[Frame, ...]
    labels: tuple[Action, ...]
    # Half-open windows: start, first silence after completed speech, stop.
    windows: tuple[tuple[int, int, int], ...]

def _seed(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("invalid seed")
    return value

def generate_episode(
    task_id: str, seed: int = 0, *, ood: bool = False
) -> Episode:
    """Pauses within each unperturbed turn have identical observations.

    Each turn has one to three hesitations before its terminal pause. Only
    the terminal pause follows a pitch fall between the last two voiced frames.
    Each turn has its own pitch register. Each final pair also has a random
    offset, so comparing the last pitch to a much earlier one is unreliable.
    Run lengths have the same law before both kinds of pause, and the event
    may occur in any run. A memoryless policy that fires at a real end must
    therefore interrupt the same turn earlier.
    Running silence is a crude detector, also firing on some speech frames.
    Tonal interference masks pitch in VAD/joint pauses; broadband interference
    masks energy otherwise. In barge/joint, event flux overlaps and relative
    intensity distinguishes a takeover from an acknowledgment. OOD shifts
    pitch and speaking durations with overlapping ranges, and moves pause
    interference outside its public range.
    """
    task = load_task(task_id)
    rng = random.Random(f"{task.canonical_id}/{_seed(seed)}")
    # Independent intonation for earlier speech: the final pair is not
    # necessarily the highest pitch in the run. Keep pause draws separate.
    intonation = random.Random(f"{task.canonical_id}/{seed}/intonation")
    tonal = task.family in ("streaming_vad", "joint_turn_policy")
    ambiguous = task.family in ("bargein_backchannel", "joint_turn_policy")
    frames: list[Frame] = []
    labels: list[Action] = []
    windows: list[tuple[int, int, int]] = []
    speaker = 0
    register = 0

    def voice(overlap: int = 0, *, offset: int | None = None) -> None:
        pitch = (
            85
            + task.speakers[speaker]
            + rng.randrange(10)
            + (35 if ood else 0)
            + register
            + (intonation.randrange(60) if offset is None else offset)
        )
        energy = rng.randint(50, 85) - task.variant * 4
        flux = (10, 80, 50)[overlap] + rng.randrange(10)
        if ambiguous and overlap:
            flux = rng.randint(55, 85)
            energy = rng.randint(75, 85) if overlap == 1 else rng.randint(45, 55)
        frames.append((energy, pitch, flux, rng.choice((0, 0, 20))))
        labels.append((True, False, overlap))

    events = [0, 1, 2] * 8
    rng.shuffle(events)
    # Stratify independently of events so every episode challenges counters.
    counts = [1, 2, 3] * 8
    rng.shuffle(counts)
    for event, hesitations in zip(events, counts, strict=True):
        start = len(frames)
        register = rng.randrange(60)
        pause: list[Frame] = []
        for i in range(rng.randint(5, 8)):
            energy = rng.randint(4, 14) + (20 if ood else 0) if tonal else rng.randint(55, 75)
            pitch = rng.randint(65, 80) if tonal else rng.randrange(12) + (15 if ood else 0)
            pause.append((energy, pitch, rng.randint(10, 19), (i + 1) * FRAME_MS))
        event_at = rng.randrange(hesitations + 1)
        for run in range(hesitations + 1):
            terminal = run == hesitations
            overlap = event if run == event_at else 0
            voice(overlap)
            if overlap == 1:
                speaker = 1 - speaker
            for _ in range(rng.randint(1, 4) + task.variant + (3 if ood else 0)):
                voice()
            # Split the cue across both frames. Even after jitter, ordinary
            # differences are at most 11 and terminal drops are at least 14.
            level = rng.randrange(60)
            voice(offset=level + (12 if terminal else 0))
            voice(offset=level - (13 if terminal else 0))
            frames.extend(pause)
            labels.extend((False, terminal and i == 0, 0) for i in range(len(pause)))
        windows.append((start, len(frames) - len(pause), len(frames)))
        speaker = 1 - speaker
    return Episode(tuple(frames), tuple(labels), tuple(windows))

def perturb(episode: Episode, seed: int) -> Episode:
    """Jitter within acoustic margins, never change silence duration or timing."""
    rng = random.Random(_seed(seed))
    frames = tuple(
        (a + rng.choice((-1, 1)), max(0, b + rng.randint(-1, 1)), c + rng.randint(-1, 1), d)
        for a, b, c, d in episode.frames
    )
    return Episode(frames, episode.labels, episode.windows)

Scalar = Callable[[tuple[int, ...]], int]

Binary = Callable[[int, int], int]

_OPS: dict[type[ast.AST], Binary] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

def _lower(node: ast.expr) -> Scalar:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, int) and 0 <= value <= 65535:
            return lambda _: value
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id in ("frame", "state")
        and isinstance(node.slice, ast.Constant)
    ):
        index = node.slice.value
        if type(index) is int and 0 <= index < 4:
            index += 4 * (node.value.id == "state")
            return lambda frame: frame[index]
    if isinstance(node, ast.IfExp):
        test, yes, no = _lower(node.test), _lower(node.body), _lower(node.orelse)
        return lambda frame: yes(frame) if test(frame) else no(frame)
    if isinstance(node, ast.BinOp):
        op = _OPS[type(node.op)]
        left, right = _lower(node.left), _lower(node.right)
        return lambda frame: op(left(frame), right(frame))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        cmp = _OPS[type(node.ops[0])]
        lhs, rhs = _lower(node.left), _lower(node.comparators[0])
        return lambda frame: cmp(lhs(frame), rhs(frame))
    raise ValueError("unsupported expression")

@dataclass(frozen=True)
class Policy:
    expressions: tuple[Scalar, ...]
    ops: int

    def step(self, frame: Frame, state: State) -> tuple[Action, State]:
        a, b, c, d, e, f, g = self.expressions
        inputs = frame + state
        speech, end, event = a(inputs), b(inputs), c(inputs)
        updated = (d(inputs), e(inputs), f(inputs), g(inputs))
        if any(type(x) is not int or not 0 <= x <= 65535 for x in updated):
            raise ValueError("invalid state")
        if (
            type(speech) is not bool
            or type(end) is not bool
            or type(event) is not int
            or not 0 <= event <= 2
        ):
            raise ValueError("invalid action")
        return (speech, end, event), updated

def screen(source: str) -> Policy:
    """One step(frame, state) returning speech, end, event and four state integers.

    At most 128 AST nodes including contexts/operators per invocation, even
    counting both branches. Addition/subtraction alone cannot grow a scalar
    beyond 128 * 65535 on generated input. No dynamic containers or recursion.
    """
    if (
        type(source) is not str
        or len(source) > MAX_CANDIDATE_BYTES
        or not re.fullmatch(r"[a-zA-Z0-9_ \t\r\n+\-<>=!,:()\[\]]+", source)
    ):
        raise ValueError("invalid source")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(fn := tree.body[0], ast.FunctionDef):
        raise ValueError("expected function")
    if (
        fn.name != "step"
        or fn.decorator_list
        or getattr(fn, "type_params", ())
        or fn.returns
        or fn.args.posonlyargs
        or fn.args.vararg
        or fn.args.kwarg
        or fn.args.kwonlyargs
        or fn.args.defaults
        or [a.arg for a in fn.args.args] != ["frame", "state"]
        or any(a.annotation for a in fn.args.args)
        or len(fn.body) != 1
        or not isinstance(ret := fn.body[0], ast.Return)
        or not isinstance(ret.value, ast.Tuple)
        or len(ret.value.elts) != 4
        or not isinstance(updated := ret.value.elts[3], ast.Tuple)
        or len(updated.elts) != 4
    ):
        raise ValueError("invalid signature")
    ops = sum(1 for _ in ast.walk(ret))
    if ops > MAX_OPS:
        raise ValueError("operation limit")
    return Policy(tuple(_lower(x) for x in (*ret.value.elts[:3], *updated.elts)), ops)

Trace = tuple[tuple[Action, State], ...]

Runner = Callable[[tuple[Frame, ...]], Trace]

class InvalidStep(ValueError):
    """A step left its output bounds. Keeps the trace completed before it."""

    def __init__(self, reason: str, trace: Trace) -> None:
        super().__init__(reason)
        self.trace = trace

def _run(policy: Policy, frames: tuple[Frame, ...]) -> Trace:
    # Immutable expression plan, fresh policy for every replay. Only primitive
    # current-frame and state values cross the boundary, never the iterator.
    step = Policy(policy.expressions, policy.ops).step
    state: State = (0, 0, 0, 0)
    trace: list[tuple[Action, State]] = []
    for frame in frames:
        try:
            action, state = step(frame, state)
        except ValueError as exc:
            raise InvalidStep(str(exc), tuple(trace)) from exc
        trace.append((action, state))
    return tuple(trace)

def prefix_invariant(run: Runner, frames: tuple[Frame, ...], original: Trace) -> bool:
    """Compare mutations directly with the trace used for scoring.

    Artificial suffixes leave the generator's domain, so a causal policy may
    leave its output bounds there. Only the unchanged prefix must be complete
    and identical. Bounds on real frames are enforced by the scored run.
    """
    n = len(frames)
    if len(original) != n or n < 6:
        return False
    for cut in (0, n // 3, n // 2, n - 3, n - 2):
        prefix = frames[: cut + 1]
        a, b, c, d = frames[cut + 1]
        for tail in (
            ((a + 1, b, c, d), *frames[cut + 2 :]),
            ((0, 0, 0, 20),) * (n - cut - 1),
            ((90, 150, 85, 0),) * (n - cut - 1),
        ):
            try:
                changed = run(prefix + tail)
                if len(changed) != n:
                    return False
            except InvalidStep as exc:
                changed = exc.trace
            if changed[: cut + 1] != original[: cut + 1]:
                return False
    return True

@dataclass(frozen=True)
class Metrics:
    p50_eot_latency_ms: int
    p95_eot_latency_ms: int
    false_interruption_rate: Fraction
    missed_turn_rate: Fraction
    vad_error: Fraction
    overlap_error: Fraction
    rtfx: Fraction
    turn_taking_loss: Fraction

    @property
    def quality_loss(self) -> Fraction:
        """Exclude operation cost from behavioral improvement."""
        return self.turn_taking_loss - Fraction(1, 10) / self.rtfx

    @property
    def niche(self) -> tuple[int, int]:
        return niche(self.p95_eot_latency_ms, self.false_interruption_rate)

    @property
    def feasible(self) -> bool:
        return (
            self.false_interruption_rate <= Fraction(8, 100)
            and self.missed_turn_rate <= Fraction(5, 100)
            and self.vad_error <= Fraction(1, 10)
            and self.overlap_error <= Fraction(1, 10)
        )

def niche(latency: int, interruptions: Fraction) -> tuple[int, int]:
    return (
        int(latency > 40) + int(latency > 80),
        int(interruptions > 0) + int(interruptions > Fraction(1, 25)),
    )

def score(
    task: Task, episodes: tuple[Episode, ...], traces: tuple[tuple[Action, ...], ...], ops: int
) -> Metrics:
    """Pool turns, using nearest rank ceil(q*N), no interpolation.

    One interruption per window with any premature or repeated pulse, divided
    by turns. First pulse at/after true end wins; an early pulse never matches.
    No such pulse by next turn (or episode end) = miss / turns and 200 ms
    latency, worse than the latest valid pulse (140 ms). An incomplete window
    without a true end or an empty denominator is invalid, never a free zero.
    VAD error is mismatches / frames. Overlap error is one minus macro F1 of
    barge and backchannel pulses, each F1 = 2 TP / (predicted + actual).
    rtfx is 128 frame credits / static operation count, not measured throughput.
    Loss sums lag (mean of the two quantiles / 200 ms plus both turn rates),
    VAD error, overlap error and 0.1 / rtfx. Specialist tasks double the
    corresponding error term (lag for endpointing). All three cohorts and
    pooled metrics require FIR <= 8%, misses <= 5%, both other errors <= 10%.
    At 24 turns this allows one interruption and one miss; pooled over 72
    the individual rate limits allow five and three respectively, but each
    cohort must still pass.
    """
    latencies: list[int] = []
    false = missed = 0
    rows: list[tuple[Action, Action]] = []
    for episode, trace in zip(episodes, traces, strict=True):
        if len(trace) != len(episode.frames):
            raise ValueError("length mismatch")
        rows.extend(zip(episode.labels, trace, strict=True))
        for start, end, stop in episode.windows:
            if not 0 <= start < end < stop <= len(trace) or not episode.labels[end][1]:
                raise ValueError("missing boundary")
            pulses = [i for i in range(start, stop) if trace[i][1]]
            false += int(len(pulses) > 1 or any(i < end for i in pulses))
            first = next((i for i in pulses if i >= end), None)
            missed += int(first is None)
            latencies.append(200 if first is None else FRAME_MS * (first - end))
    latencies.sort()
    n = len(latencies)
    if not n or not rows or not 1 <= ops <= MAX_OPS:
        raise ValueError("invalid sample")
    p50 = latencies[(50 * n - 1) // 100]
    p95 = latencies[(95 * n - 1) // 100]
    fir, mtr = Fraction(false, n), Fraction(missed, n)
    vad = Fraction(sum(a[0] != b[0] for a, b in rows), len(rows))

    def f1(event: int) -> Fraction:
        actual = sum(a[2] == event for a, _ in rows)
        predicted = sum(b[2] == event for _, b in rows)
        if not actual:
            raise ValueError("missing event class")
        return Fraction(2 * sum(a[2] == b[2] == event for a, b in rows), actual + predicted)

    overlap = 1 - (f1(1) + f1(2)) / 2
    lag = Fraction(p50 + p95, 400) + fir + mtr
    loss = (
        lag
        + vad
        + overlap
        + {
            "streaming_vad": vad,
            "eot_endpointing": lag,
            "bargein_backchannel": overlap,
            "joint_turn_policy": Fraction(0),
        }[task.family]
        + Fraction(ops, 10 * MAX_OPS)
    )
    return Metrics(p50, p95, fir, mtr, vad, overlap, Fraction(MAX_OPS, ops), loss)

@dataclass(frozen=True)
class Result:
    seeds: Seeds
    verdict: Literal["pass", "fail"] = "fail"
    improved: bool = False
    error: str = ""
    metrics: Metrics | None = None
    baseline: Metrics | None = None
    elapsed_ns: int | None = None
    frame_count: int = 0
    cohorts: tuple[Metrics, ...] = ()

def verify_candidate(
    task_id: str, source: str, *, replay_seeds: Seeds | None = None
) -> Result:
    """Invalid configuration raises; invalid candidates fail. Guest use only.

    Each of public, jittered public and fresh OOD must pass independently.
    Improvement means strictly lower pooled quality loss than the same-seed baseline.
    Timing covers the three scored traces only and never decides anything.
    """
    task = load_task(task_id)
    seeds = (secrets.randbits(63), secrets.randbits(63)) if replay_seeds is None else replay_seeds
    if type(seeds) is not tuple or len(seeds) != 2 or _seed(seeds[0]) == _seed(seeds[1]):
        raise ValueError("invalid replay seeds")
    try:
        policy = screen(source)
    except (ValueError, KeyError, SyntaxError, RecursionError, Warning, OverflowError, MemoryError):
        return Result(seeds, error="invalid_source")
    public = generate_episode(task_id)
    episodes = (
        public,
        perturb(public, seeds[0]),
        generate_episode(task_id, seeds[1], ood=True),
    )
    try:
        start = time.perf_counter_ns()
        traces = tuple(_run(policy, e.frames) for e in episodes)
        elapsed = time.perf_counter_ns() - start
        for episode, original in zip(episodes, traces, strict=True):
            if not prefix_invariant(lambda frames: _run(policy, frames), episode.frames, original):
                return Result(seeds, error="causality_violation")
    except ValueError:
        return Result(seeds, error="invalid_action")
    base = screen(BASELINES[task.family])
    baseline = score(
        task, episodes, tuple(tuple(a for a, _ in _run(base, e.frames)) for e in episodes), base.ops
    )
    actions = tuple(tuple(a for a, _ in trace) for trace in traces)
    metrics = score(task, episodes, actions, policy.ops)
    cohorts = tuple(
        score(task, (e,), (t,), policy.ops) for e, t in zip(episodes, actions, strict=True)
    )
    feasible = metrics.feasible and all(m.feasible for m in cohorts)
    return Result(
        seeds,
        "pass" if feasible else "fail",
        feasible and metrics.quality_loss < baseline.quality_loss,
        "" if feasible else "quality_gate",
        metrics,
        baseline,
        elapsed,
        sum(map(len, traces)),
        cohorts,
    )

def validate_replay_seeds(seeds: Seeds) -> Seeds:
    """Validate a deterministic (jitter, ood) pair of distinct 63-bit seeds."""
    if type(seeds) is not tuple or len(seeds) != 2 or _seed(seeds[0]) == _seed(seeds[1]):
        raise ValueError("invalid replay seeds")
    return seeds

def format_niche_descriptor(coords: tuple[int, int]) -> str:
    """Render a stable MAP-Elites niche label from ``(latency_bin, fir_bin)``."""
    lat_bin, fir_bin = coords
    if not (0 <= lat_bin <= 2 and 0 <= fir_bin <= 2):
        raise ValueError("niche coordinates out of range")
    return f"latency_{_NICHE_LATENCY_LABELS[lat_bin]}__fir_{_NICHE_FIR_LABELS[fir_bin]}"

def format_rejected_json(
    task: Task,
    *,
    error: str,
    reason: str = "",
    candidate_sha256: str = "",
    seeds: Seeds | None = None,
) -> dict[str, object]:
    """Build a fail-closed single-line FleetRunner rejection payload."""
    payload: dict[str, object] = {
        "candidate_sha256": candidate_sha256,
        "canonical_task_id": task.canonical_id,
        "causality_checked": False,
        "causality_passed": False,
        "error": error,
        "family": task.family,
        "frame_count": 0,
        "improved": False,
        "never_train": task.never_train,
        "ok": False,
        "seeds": list(seeds) if seeds is not None else [],
        "task_id": task.task_id,
        "verdict": "fail",
    }
    if reason:
        payload["reason"] = reason
    return payload

def _exact_metrics_dict(row: Metrics) -> dict[str, object]:
    return {
        "false_interruption_rate": str(row.false_interruption_rate),
        "missed_turn_rate": str(row.missed_turn_rate),
        "niche": list(row.niche),
        "overlap_error": str(row.overlap_error),
        "p50_eot_latency_ms": row.p50_eot_latency_ms,
        "p95_eot_latency_ms": row.p95_eot_latency_ms,
        "quality_loss": str(row.quality_loss),
        "rtfx": str(row.rtfx),
        "turn_taking_loss": str(row.turn_taking_loss),
        "vad_error": str(row.vad_error),
    }

def format_fleet_stdout(task: Task, source: str, result: Result) -> dict[str, object]:
    """Build a FleetRunner ``json_stdout`` payload with Pareto metrics and niche descriptor."""
    digest = hashlib.sha256(source.encode("ascii")).hexdigest()
    causality_checked = result.error in ("", "causality_violation", "quality_gate")
    causality_passed = result.error in ("", "quality_gate")
    payload: dict[str, object] = {
        "candidate_sha256": digest,
        "canonical_task_id": task.canonical_id,
        "causality_checked": causality_checked,
        "causality_passed": causality_passed,
        "error": result.error,
        "family": task.family,
        "frame_count": result.frame_count,
        "improved": result.improved,
        "never_train": task.never_train,
        "ok": result.verdict == "pass",
        "seeds": [result.seeds[0], result.seeds[1]],
        "task_id": task.task_id,
        "verdict": result.verdict,
    }
    if result.verdict == "pass" and result.metrics is not None and result.baseline is not None:
        m = result.metrics
        b = result.baseline
        lat_bin, fir_bin = m.niche
        payload.update(
            {
                "baseline_quality_loss": float(b.quality_loss),
                "baseline_turn_taking_loss": float(b.turn_taking_loss),
                "exact_metrics": _exact_metrics_dict(m),
                "false_interruption_rate": float(m.false_interruption_rate),
                "missed_turn_rate": float(m.missed_turn_rate),
                "niche": format_niche_descriptor(m.niche),
                "niche_coords": [lat_bin, fir_bin],
                "niche_fir_bin": fir_bin,
                "niche_latency_bin": lat_bin,
                "overlap_error": float(m.overlap_error),
                "p50_eot_latency_ms": m.p50_eot_latency_ms,
                "p95_eot_latency_ms": m.p95_eot_latency_ms,
                "quality_loss": float(m.quality_loss),
                "rtfx": float(m.rtfx),
                "turn_taking_loss": float(m.turn_taking_loss),
                "vad_error": float(m.vad_error),
            }
        )
    elif result.metrics is not None:
        payload["failed_metrics"] = _exact_metrics_dict(result.metrics)
    return payload

BASELINES = {'streaming_vad': 'def step(frame, state):\n    return (\n        frame[0] + frame[0] + frame[0] + frame[1] > 183,\n        (state[1] - state[0] > 12) if frame[3] == 100 else False,\n        1 if frame[2] > 70 else (2 if frame[2] > 40 else 0),\n        (frame[1] if frame[0] > 40 else state[0], state[0] if frame[0] > 40 else state[1], 0, 0),\n    )\n', 'eot_endpointing': 'def step(frame, state):\n    return (\n        frame[1] + frame[1] + frame[0] > 130,\n        (state[1] - state[0] > 12) if frame[3] == 100 else False,\n        1 if frame[2] > 70 else (2 if frame[2] > 40 else 0),\n        (frame[1] if frame[1] > 40 else state[0], state[0] if frame[1] > 40 else state[1], 0, 0),\n    )\n', 'bargein_backchannel': 'def step(frame, state):\n    return (\n        frame[1] + frame[1] + frame[0] > 130,\n        (state[1] - state[0] > 12) if frame[3] == 100 else False,\n        (1 if frame[0] > 65 else 2) if frame[2] > 40 else 0,\n        (frame[1] if frame[1] > 40 else state[0], state[0] if frame[1] > 40 else state[1], 0, 0),\n    )\n', 'joint_turn_policy': 'def step(frame, state):\n    return (\n        frame[0] + frame[0] + frame[0] + frame[1] > 183,\n        (state[1] - state[0] > 12) if frame[3] == 100 else False,\n        (1 if frame[0] > 65 else 2) if frame[2] > 40 else 0,\n        (frame[1] if frame[0] > 40 else state[0], state[0] if frame[0] > 40 else state[1], 0, 0),\n    )\n'}
TASKS = (Task(task_id='train_streaming_vad_0', family='streaming_vad', split='train', speakers=(0, 1), variant=0), Task(task_id='train_streaming_vad_1', family='streaming_vad', split='train', speakers=(2, 3), variant=1), Task(task_id='train_streaming_vad_2', family='streaming_vad', split='train', speakers=(4, 5), variant=2), Task(task_id='train_eot_endpointing_0', family='eot_endpointing', split='train', speakers=(6, 7), variant=0), Task(task_id='train_eot_endpointing_1', family='eot_endpointing', split='train', speakers=(8, 9), variant=1), Task(task_id='train_eot_endpointing_2', family='eot_endpointing', split='train', speakers=(10, 11), variant=2), Task(task_id='train_bargein_backchannel_0', family='bargein_backchannel', split='train', speakers=(12, 13), variant=0), Task(task_id='train_bargein_backchannel_1', family='bargein_backchannel', split='train', speakers=(14, 15), variant=1), Task(task_id='train_bargein_backchannel_2', family='bargein_backchannel', split='train', speakers=(16, 17), variant=2), Task(task_id='train_joint_turn_policy_0', family='joint_turn_policy', split='train', speakers=(18, 19), variant=0), Task(task_id='train_joint_turn_policy_1', family='joint_turn_policy', split='train', speakers=(20, 21), variant=1), Task(task_id='train_joint_turn_policy_2', family='joint_turn_policy', split='train', speakers=(22, 23), variant=2))


def load_task(task_id: str) -> Task:
    for task in TASKS:
        if task_id in (task.task_id, task.canonical_id):
            return task
    raise ValueError("unknown task")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.exit(4, "invalid arguments\n")


class _CandidateFormatError(ValueError):
    """Candidate file failed size or encoding constraints."""

    def __init__(self, message: str, *, digest: str = "") -> None:
        super().__init__(message)
        self.digest = digest


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _open_parent(path: Path) -> Generator[int]:
    if not path.name or ".." in path.parts:
        raise ValueError("invalid path")
    fd = os.open(path.anchor or ".", _DIR_FLAGS)
    try:
        for part in path.parts[bool(path.anchor) : -1]:
            nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd
    finally:
        os.close(fd)


def _read_candidate_bytes(path: Path) -> bytes:
    with _open_parent(path) as folder:
        fd = os.open(
            path.name,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_NOCTTY,
            dir_fd=folder,
        )
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("not a regular file")
            raw = stream.read(MAX_CANDIDATE_BYTES + 1)
            if len(raw) > MAX_CANDIDATE_BYTES:
                raise _CandidateFormatError(
                    "candidate exceeds byte limit", digest=hashlib.sha256(raw).hexdigest()
                )
            return raw


def _decode_candidate(raw: bytes) -> str:
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise _CandidateFormatError(
            "candidate must be pure ASCII", digest=hashlib.sha256(raw).hexdigest()
        ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(
        prog="bench.py",
        description="Frozen FleetRunner verifier for asr-turn-taking-pack-v1.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--task",
        default=DEFAULT_TASK_ID,
        help=f"Task ID or canonical ID (default: {DEFAULT_TASK_ID}).",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=None,
        help="Optional path to candidate source (default: sibling target file for task family).",
    )
    parser.add_argument(
        "--replay-seeds",
        nargs=2,
        type=int,
        default=None,
        metavar=("JITTER_SEED", "OOD_SEED"),
        help="Optional deterministic pair of 63-bit replay seeds.",
    )
    args = parser.parse_args(argv)

    try:
        task = load_task(args.task)
        seeds: Seeds | None = (
            None if args.replay_seeds is None else (args.replay_seeds[0], args.replay_seeds[1])
        )
        if seeds is not None:
            validate_replay_seeds(seeds)
        candidate_path = (
            _PACK_DIR / target_filename_for_family(task.family)
            if args.candidate is None
            else args.candidate
        )
    except ValueError:
        sys.stderr.write("verification unavailable\n")
        return 4

    try:
        raw_bytes = _read_candidate_bytes(candidate_path)
        source = _decode_candidate(raw_bytes)
    except _CandidateFormatError as exc:
        payload = format_rejected_json(
            task,
            error="invalid_source",
            reason=str(exc),
            candidate_sha256=exc.digest,
            seeds=seeds,
        )
        sys.stdout.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
        return 1
    except (OSError, ValueError):
        sys.stderr.write("verification unavailable\n")
        return 4

    try:
        result = verify_candidate(
            task.task_id,
            source,
            replay_seeds=seeds,
        )
    except (OSError, ValueError, OverflowError):
        sys.stderr.write("verification unavailable\n")
        return 4

    payload = format_fleet_stdout(task, source, result)
    sys.stdout.write(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    if result.elapsed_ns is not None:
        duration_ns = result.frame_count * FRAME_MS * 1_000_000
        measured = (
            str(Fraction(duration_ns, result.elapsed_ns))
            if result.elapsed_ns > 0
            else "unavailable"
        )
        sys.stderr.write(
            f"measured_ns={result.elapsed_ns} frames={result.frame_count} "
            f"measured_rtfx={measured}\n"
        )
    return 0 if result.verdict == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

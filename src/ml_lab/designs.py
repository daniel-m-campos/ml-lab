"""Two-level designs around a reference point: fractions, their aliases, augmentations.

A design is centred on a reference recipe: the centre of every numeric factor and the
default level of every categorical one. A numeric factor is run below and above its
centre, a categorical factor at its reference level and at each alternative. The
factorial treatments are a regular fraction of a two-level design, so every main effect
is a balanced contrast and the alias report is exact; the reference is a treatment of
its own whenever the fraction does not already hold it, which it never does once a
factor is numeric. A cell of ``Design.levels`` is a level index: -1, 0 and +1 for a
numeric factor, 0 for a categorical factor's reference level and 1, 2, 3 for its
options. The reference is the row of zeros.

A design is plain arrays. ``ml_lab.stages`` turns its rows into pipelines and
``ml_lab.reads`` reads the scores back.

Examples
--------
>>> design = fraction([Column("depth", numeric=True), Column("rate", numeric=True),
...                    Column("encoder")], size=4)
>>> design.levels.tolist()
[[0, 0, 0], [-1, -1, 0], [1, -1, 1], [-1, 1, 1], [1, 1, 0]]
>>> design.resolution
3
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Sequence

import numpy as np

from ml_lab.identity import Refused

SEARCH_LIMIT = 20_000
"""Generator sets compared exhaustively; past it the generators are chosen one at a
time."""
MAX_OPTIONS = 3


RESOLUTION = {
    0: "given as a list and fitted by least squares",
    2: "resolution II",
    3: "resolution III",
    4: "resolution IV",
    5: "resolution V or higher",
}
"""A design's resolution in words; 0 is a design given as a list."""


@dataclasses.dataclass(frozen=True)
class Column:
    """One factor of a design.

    Attributes
    ----------
    name : str
        The factor's name.
    numeric : bool
        Whether the reference is the factor's centre, with a level below and a level
        above it. A categorical factor's reference is its default level.
    options : int
        A categorical factor's alternatives to its reference level: one to three. Two
        or three take two of the design's two-level columns.
    whole : bool
        Whether the factor is expensive to change, so that the rest of the design is
        repeated inside each of its levels: a whole-plot factor.
    axial : float
        How far a numeric factor's axial treatments sit from the reference, in
        steps. At 1 they are its low and high levels; past 1 they are level
        indices -2 and 2.
    grid : bool
        Whether a numeric factor's level index counts steps from the reference,
        any whole number of them: the levels of a grid, which ``listed`` and
        ``grid`` lay out. It has no axial treatments.
    """

    name: str
    numeric: bool = False
    options: int = 1
    whole: bool = False
    axial: float = 1.0
    grid: bool = False

    @property
    def width(self) -> int:
        """The two-level columns the factor takes."""
        return 1 if self.numeric or self.options == 1 else 2


@dataclasses.dataclass(frozen=True)
class Aliases:
    """Which effects a design cannot tell apart.

    Attributes
    ----------
    mains : dict[str, tuple[str, ...]]
        Per main effect, the two-factor interactions that share its contrast.
    pairs : tuple[tuple[str, ...], ...]
        Groups of two-factor interactions that share a contrast with each other and
        with no main effect; a group of one is an interaction the design reads alone.
    resolution : int
        3 when a main effect shares a contrast with a two-factor interaction, 4 when
        only interactions share with each other, 5 when none does.
    """

    mains: dict[str, tuple[str, ...]]
    pairs: tuple[tuple[str, ...], ...]
    resolution: int


@dataclasses.dataclass(frozen=True, eq=False)
class Design:
    """The treatments of a design and how they were laid out.

    Attributes
    ----------
    columns : tuple[Column, ...]
        The factors, in the order of ``levels``' columns.
    signs : np.ndarray
        The factorial treatments as -1 and +1, one column per two-level column: a factor
        with two or three options holds two.
    generators : tuple[str, ...]
        How each generated column was made from the others, as ``"e = a*b*c"``; empty
        for a full factorial and for a design made by augmenting another.
    extra : np.ndarray | None
        Treatments beside the factorial ones, as level indices: the axial
        treatments ``composite`` adds, or every treatment of a design given as a
        list, which has no factorial ones.
    """

    columns: tuple[Column, ...]
    signs: np.ndarray
    generators: tuple[str, ...] = ()
    extra: np.ndarray | None = None

    @property
    def factors(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def factorial(self) -> np.ndarray:
        """The factorial treatments as level indices, one column per factor."""
        out = np.zeros((len(self.signs), len(self.columns)), dtype=np.int8)
        at = 0
        for j, column in enumerate(self.columns):
            part = self.signs[:, at : at + column.width]
            out[:, j] = _decode(column, part)
            at += column.width
        return out

    @property
    def listed(self) -> bool:
        """Whether the design was given as a list of treatments, not laid out as
        a two-level fraction: its terms are separated by least squares on the
        treatments it holds, and it has no alias structure to report.
        """
        return len(self.signs) == 0

    @property
    def centre(self) -> bool:
        """Whether the reference is a treatment of its own, outside the factorial
        treatments.
        """
        return not (self.factorial == 0).all(axis=1).any()

    @property
    def levels(self) -> np.ndarray:
        """Every treatment as level indices: the reference first when it is a treatment
        of its own, then the factorial treatments, then any extra ones.
        """
        treatments = self.factorial
        if self.extra is not None:
            treatments = np.vstack([treatments, self.extra])
        if not self.centre:
            return treatments
        return np.vstack(
            [np.zeros((1, treatments.shape[1]), dtype=np.int8), treatments]
        )

    @property
    def reference(self) -> int:
        """The row of ``levels`` that is the reference."""
        return int(np.flatnonzero((self.levels == 0).all(axis=1))[0])

    @property
    def resolution(self) -> int:
        return self.aliases().resolution

    def aliases(self) -> Aliases:
        """The main effects and two-factor interactions that share a contrast.

        Raises
        ------
        Refused
            When two effects overlap in part: neither separable nor sharing one
            contrast. A regular fraction and its fold-overs never do.
        """
        if self.listed:
            return Aliases({}, (), 0)
        names = _column_names(self.columns)
        owner = [c.name for c in self.columns for _ in range(c.width)]
        terms: dict[str, np.ndarray] = {}
        for i, name in enumerate(names):
            terms[name] = self.signs[:, i].astype(float)
        for i, j in itertools.combinations(range(len(names)), 2):
            product = (self.signs[:, i] * self.signs[:, j]).astype(float)
            if owner[i] == owner[j]:
                terms[f"{names[i]}*{names[j]}"] = product
            else:
                terms[f"{names[i]}:{names[j]}"] = product
        main = [t for t in terms if ":" not in t]
        groups: list[list[str]] = []
        for term, column in terms.items():
            for group in groups:
                overlap = abs(float(column @ terms[group[0]])) / len(column)
                if overlap > 1 - 1e-9:
                    group.append(term)
                    break
                if overlap > 1e-9:
                    raise Refused(
                        f"{term} and {group[0]} overlap in part ({overlap:.2f}); the "
                        "treatments are not a regular two-level fraction, so their "
                        "effects are neither separable nor aliased"
                    )
            else:
                groups.append([term])
        mains: dict[str, tuple[str, ...]] = {}
        pairs: list[tuple[str, ...]] = []
        clash = False
        for group in groups:
            held = [t for t in group if t in main]
            clash = clash or len({_factor(t) for t in held}) > 1
            if held:
                for term in held:
                    mains[term] = tuple(t for t in group if t not in main)
            else:
                pairs.append(tuple(group))
        if clash:
            resolution = 2
        elif any(mains.values()):
            resolution = 3
        elif any(len(group) > 1 for group in pairs):
            resolution = 4
        else:
            resolution = 5
        return Aliases(mains, tuple(pairs), resolution)

    def markdown(self) -> str:
        """The treatments and the alias report as a markdown section."""
        aliases = self.aliases()
        lines = [
            f"{len(self.levels)} treatments over {len(self.columns)} factors, "
            f"{RESOLUTION[aliases.resolution]}."
        ]
        if self.generators:
            lines.append("Generators: " + ", ".join(self.generators) + ".")
        lines += ["", "| treatment | " + " | ".join(self.factors) + " |"]
        lines.append("|---|" + "---|" * len(self.columns))
        for i, row in enumerate(self.levels):
            cells = " | ".join(
                _cell(c, v) for c, v in zip(self.columns, row, strict=True)
            )
            mark = " (reference)" if i == self.reference else ""
            lines.append(f"| {i}{mark} | {cells} |")
        shared = {m: a for m, a in aliases.mains.items() if a}
        if shared:
            lines += ["", "Main effects that share a contrast with interactions:"]
            lines += [f"- {m} with {', '.join(a)}" for m, a in shared.items()]
        tied = [g for g in aliases.pairs if len(g) > 1]
        if tied:
            lines += ["", "Interactions that share a contrast with each other:"]
            lines += [f"- {' = '.join(group)}" for group in tied]
        return "\n".join(lines)


# Public Functions ===================================================================


def fraction(columns: Sequence[Column], size: int | None = None) -> Design:
    """A regular two-level fraction of the factors, with the reference as a treatment.

    The cheap factors share ``size`` factorial treatments: the first ``log2(size)``
    two-level columns are laid out in full and each further column is a product of some
    of them, chosen for the highest resolution and then the fewest two-factor
    interactions sharing a contrast. Signs are set so that the treatment with every
    factor at its low or reference level is in the fraction. A whole-plot factor is not
    part of the fraction: the fraction is repeated inside each of its levels, so a
    cached level serves every treatment of its plot.

    Parameters
    ----------
    columns : Sequence[Column]
        The factors. One factor is a candidate against the reference.
    size : int, optional
        The factorial treatments of the cheap factors, a power of two; the full
        factorial when not given.

    Returns
    -------
    Design
        The fraction; its ``levels`` add the reference when no factorial treatment is
        it.

    Raises
    ------
    Refused
        When there is no factor, a name repeats, a factor has no or
        more than three options, ``size`` is not a power of two, or the cheap factors
        do not fit ``size`` with every main effect clear of the others.

    Examples
    --------
    >>> six = [Column(name) for name in "abcdef"]
    >>> fraction(six, size=16).resolution
    4
    """
    columns = tuple(columns)
    _refuse_columns(columns)
    cheap = [c for c in columns if not c.whole]
    width = sum(c.width for c in cheap)
    full = 2**width
    count = full if size is None else size
    if count < 2 or count & (count - 1) or count > full:
        raise Refused(
            f"size={count}: the cheap factors take {width} two-level columns, so the "
            f"factorial treatments are a power of two up to {full}"
        )
    basic = count.bit_length() - 1
    signs, words = _fraction(cheap, basic)
    names = _column_names(cheap)
    generators = tuple(
        f"{names[basic + i]} = {'*'.join(names[j] for j in word)}"
        for i, word in enumerate(words)
    )
    whole = [c for c in columns if c.whole]
    wide = sum(c.width for c in whole)
    plots = np.array(
        list(itertools.product((-1, 1), repeat=wide)), dtype=np.int8
    ).reshape(2**wide, wide)
    crossed = np.hstack(
        [np.repeat(plots, len(signs), axis=0), np.tile(signs, (len(plots), 1))]
    )
    order = _positions(columns, whole + cheap)
    return Design(columns, crossed[:, order], generators)


def fold_over(design: Design, factor: str | None = None) -> Design:
    """The design with its mirror treatments added, which separates aliased effects.

    A full fold-over reverses every two-level column; added to a resolution III
    fraction it clears every main effect of the two-factor interactions. Folding on
    one factor reverses that factor's columns only, and clears that factor's main
    effect and every interaction with it.

    Parameters
    ----------
    design : Design
        The design already run.
    factor : str, optional
        The factor to fold on; every factor when not given.

    Returns
    -------
    Design
        The earlier treatments followed by the new ones, twice the factorial treatments.
        The new treatments are ``added(design, folded)``.

    Raises
    ------
    Refused
        When ``factor`` is not in the design.
    """
    if design.listed:
        raise Refused(
            "fold_over augments a two-level fraction; a listed design is augmented by "
            "listing more treatments"
        )
    flip = np.ones(design.signs.shape[1], dtype=np.int8)
    if factor is None:
        flip[:] = -1
    else:
        if factor not in design.factors:
            raise Refused(f"{factor} is not a factor of the design: {design.factors}")
        at = 0
        for column in design.columns:
            if column.name == factor:
                flip[at : at + column.width] = -1
            at += column.width
    return Design(design.columns, np.vstack([design.signs, design.signs * flip]))


def add_factor(design: Design, column: Column) -> Design:
    """The design with a new categorical factor, every earlier treatment at its
    reference level.

    The earlier treatments are repeated with the new factor at its alternative, so the
    factor is a full extra column and no effect that was clear loses that. A numeric
    factor cannot be added this way: the earlier treatments sit at its centre, not below
    it, so it enters a new stage.

    Parameters
    ----------
    design : Design
        The design already run.
    column : Column
        The new factor: categorical, one option.

    Returns
    -------
    Design
        The earlier treatments followed by the new ones.

    Raises
    ------
    Refused
        When the factor is numeric, has more than one option, or is already in the
        design.
    """
    if design.listed:
        raise Refused(
            "add_factor augments a two-level fraction; a listed design is augmented by "
            "listing more treatments"
        )
    if column.numeric or column.options != 1 or column.name in design.factors:
        raise Refused(
            f"add_factor takes a new categorical factor with one option; got "
            f"{column} for a design over {design.factors}"
        )
    n = len(design.signs)
    new = np.repeat(np.array([-1, 1], dtype=np.int8), n)[:, None]
    signs = np.hstack([np.vstack([design.signs, design.signs]), new])
    return Design((*design.columns, column), signs)


def listed(columns: Sequence[Column], rows: Sequence[Sequence[int]]) -> Design:
    """A design given as a list of treatments, each a level index per factor.

    A two-level fraction reads at most three levels of a factor. A list holds any
    treatments: a full grid, a path of steps along a gradient, a grid with more
    treatments added. A numeric factor whose column is a ``grid`` takes any whole
    number of steps from the reference as its level index; another numeric factor
    takes -1 and 1 (and -2 and 2 for its axial treatments), and a categorical one
    its options. The read fits the stage's terms to the list by least squares in
    each block and refuses terms the list cannot separate.

    Parameters
    ----------
    columns : Sequence[Column]
        The factors.
    rows : Sequence[Sequence[int]]
        The treatments. The reference, every factor at 0, is a treatment whether
        listed or not.

    Returns
    -------
    Design
        The reference first, then the treatments in the order given.

    Raises
    ------
    Refused
        When a row is not one level per factor, a level is outside its factor's
        range, a treatment is listed twice, or the list holds no treatment beside
        the reference.
    """
    columns = tuple(columns)
    _refuse_columns(columns)
    table = np.asarray(rows)
    if table.ndim != 2 or table.shape[1] != len(columns) or table.dtype.kind != "i":
        raise Refused(
            f"a listed design takes whole level indices, one per factor of "
            f"{[c.name for c in columns]} in each row"
        )
    for j, column in enumerate(columns):
        held = table[:, j]
        low, high = (-2, 2) if column.numeric else (0, column.options)
        if column.numeric and column.grid:
            low, high = -100, 100
        if held.min() < low or held.max() > high:
            raise Refused(
                f"factor {column.name}: its level indices run from {low} to {high}"
                f"; got {sorted(set(held.tolist()))}"
                + (
                    ""
                    if not column.numeric or column.grid
                    else "; a grid's column takes any whole number of steps"
                )
            )
    if len({tuple(row) for row in table.tolist()}) < len(table):
        raise Refused("a listed design holds each treatment once")
    kept = table[(table != 0).any(axis=1)].astype(np.int8)
    if not len(kept):
        raise Refused("a listed design holds a treatment beside the reference")
    width = sum(c.width for c in columns)
    return Design(columns, np.zeros((0, width), dtype=np.int8), extra=kept)


def grid(columns: Sequence[Column], levels: Sequence[Sequence[int]]) -> Design:
    """Every combination of the level indices given per factor, as a listed design.

    Examples
    --------
    >>> a = Column("a", numeric=True, grid=True)
    >>> b = Column("b", numeric=True, grid=True)
    >>> len(grid([a, b], [range(-3, 4), range(-2, 3)]).levels)
    35

    Raises
    ------
    Refused
        As ``listed`` refuses, or when the levels are not one list per factor.
    """
    if len(levels) != len(tuple(columns)):
        raise Refused("a grid takes one list of level indices per factor")
    return listed(columns, list(itertools.product(*(list(held) for held in levels))))


def composite(design: Design) -> Design:
    """The design with two axial treatments per numeric factor: that factor below
    and above the reference, every other factor at its reference.

    With the reference and the factorial treatments this is a central composite
    design, in which each numeric factor has three levels with the others held, so
    its squared term can be told from the others'. A factor whose column has
    ``axial`` 1 takes its low and high levels; past 1 it takes a level further out
    on each side.

    Parameters
    ----------
    design : Design
        A design with a numeric factor and no axial treatments yet.

    Returns
    -------
    Design
        The same factorial treatments, with the axial ones after them; an axial
        treatment the design already holds is not repeated.

    Raises
    ------
    Refused
        When the design has no numeric factor or already has extra treatments.
    """
    numeric = [j for j, column in enumerate(design.columns) if column.numeric]
    if any(column.grid for column in design.columns):
        raise Refused("a grid's factor has no axial treatments; list its levels")
    if not numeric or design.extra is not None:
        raise Refused(
            "composite adds axial treatments once, to a design with a numeric "
            f"factor; got {design.factors} with "
            f"{0 if design.extra is None else len(design.extra)} extra treatments"
        )
    held = {tuple(row) for row in design.levels.tolist()}
    rows = []
    for j in numeric:
        reach = 1 if design.columns[j].axial == 1 else 2
        for side in (-reach, reach):
            row = [0] * len(design.columns)
            row[j] = side
            if tuple(row) not in held:
                rows.append(row)
    if not rows:
        return design
    return dataclasses.replace(design, extra=np.array(rows, dtype=np.int8))


def added(before: Design, after: Design) -> np.ndarray:
    """The treatments of ``after`` that ``before`` does not hold, as level indices over
    ``after``'s factors; a factor ``before`` lacks sits at its reference there.
    """
    held = np.zeros((len(before.levels), len(after.columns)), dtype=np.int8)
    for j, name in enumerate(after.factors):
        if name in before.factors:
            held[:, j] = before.levels[:, before.factors.index(name)]
    seen = {tuple(row) for row in held.tolist()}
    return np.array(
        [row for row in after.levels.tolist() if tuple(row) not in seen], dtype=np.int8
    ).reshape(-1, len(after.columns))


# Private Functions ==================================================================


def _refuse_columns(columns: tuple[Column, ...]):
    names = [c.name for c in columns]
    if not columns or len(set(names)) < len(names) or "" in names:
        raise Refused(f"a design needs at least one factor, each named once: {names}")
    wrong = [c.name for c in columns if not 1 <= c.options <= MAX_OPTIONS]
    if wrong:
        raise Refused(
            f"factors {wrong}: a categorical factor has one to {MAX_OPTIONS} options "
            "beside its reference level; enter more two at a time, in stages"
        )
    if all(c.whole for c in columns):
        raise Refused("every factor is a whole-plot factor; none is left to vary")


def _fraction(
    cheap: list[Column], basic: int
) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """The fraction's signs and the generator words of its generated columns."""
    width = sum(c.width for c in cheap)
    owner = [i for i, c in enumerate(cheap) for _ in range(c.width)]
    base = np.array(list(itertools.product((-1, 1), repeat=basic)), dtype=np.int8)
    base = base[:, ::-1]
    candidates = [
        word
        for size in range(2, basic + 1)
        for word in itertools.combinations(range(basic), size)
    ]
    need = width - basic
    if need > len(candidates):
        raise Refused(
            f"{width} two-level columns do not fit {2**basic} treatments; raise size "
            "or "
            "drop a factor"
        )

    def build(words: Sequence[tuple[int, ...]]) -> np.ndarray:
        made = [
            base[:, list(word)].prod(axis=1) * (-1 if len(word) % 2 == 0 else 1)
            for word in words
        ]
        return np.column_stack([base, *made]) if made else base

    def badness(words: Sequence[tuple[int, ...]]) -> tuple[int, int, int]:
        """Contrasts shared between two main effects, between a main effect and an
        interaction, and between two interactions.
        """
        signs = build(words)
        own = owner[: signs.shape[1]]
        pairs = list(itertools.combinations(range(signs.shape[1]), 2))
        products = [signs[:, i] * signs[:, j] for i, j in pairs]
        is_main = [True] * signs.shape[1] + [own[i] == own[j] for i, j in pairs]
        table = np.column_stack([signs, *products]).astype(int)
        shared = np.triu(np.abs(table.T @ table) == len(signs), 1)
        counts = [0, 0, 0]
        for a, b in np.argwhere(shared):
            counts[2 - is_main[a] - is_main[b]] += 1
        return counts[0], counts[1], counts[2]

    count = 1
    for i in range(need):
        count = count * (len(candidates) - i) // (i + 1)
    if count <= SEARCH_LIMIT:
        best = min(itertools.combinations(candidates, need), key=badness)
    else:
        chosen: list[tuple[int, ...]] = []
        for _ in range(need):
            rest = [w for w in candidates if w not in chosen]
            chosen.append(min(rest, key=lambda w: badness([*chosen, w])))
        best = tuple(chosen)
    if need and badness(best)[0]:
        raise Refused(
            f"{width} two-level columns do not fit {2**basic} treatments with every "
            "main "
            "effect clear of the others; raise size or drop a factor"
        )
    return build(best), tuple(best)


def _positions(columns: tuple[Column, ...], laid: list[Column]) -> list[int]:
    """Where each two-level column of ``columns`` sits in the layout ``laid``."""
    start: dict[str, int] = {}
    at = 0
    for column in laid:
        start[column.name] = at
        at += column.width
    return [start[c.name] + i for c in columns for i in range(c.width)]


def _decode(column: Column, part: np.ndarray) -> np.ndarray:
    """A factor's two-level columns as level indices."""
    if column.numeric:
        return part[:, 0]
    if column.width == 1:
        return (part[:, 0] > 0).astype(np.int8)
    a, b = part[:, 0] > 0, part[:, 1] > 0
    both = 3 if column.options == 3 else 0
    return np.where(a & b, both, np.where(a, 1, np.where(b, 2, 0))).astype(np.int8)


def _column_names(columns: Sequence[Column]) -> list[str]:
    """A name per two-level column: the factor's, with ``[1]`` and ``[2]`` for the
    two columns of a factor with several options.
    """
    names: list[str] = []
    for column in columns:
        if column.width == 1:
            names.append(column.name)
        else:
            names += [f"{column.name}[1]", f"{column.name}[2]"]
    return names


def _factor(term: str) -> str:
    """The factor a main-effect term belongs to."""
    return term.split("[")[0].split("*")[0]


def _cell(column: Column, value: int) -> str:
    if column.numeric and column.grid:
        return "centre" if value == 0 else f"{int(value):+d}"
    if column.numeric:
        said = {-2: "axial low", -1: "low", 0: "centre", 1: "high", 2: "axial high"}
        return said[int(value)]
    return "reference" if value == 0 else f"option {int(value)}"

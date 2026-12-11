"""Bounded AMD64 exception-directory, unwind and candidate C scope metadata parsing."""

from bisect import bisect_right
from dataclasses import dataclass, field, replace
import struct

UNW_FLAG_EHANDLER = 1
UNW_FLAG_UHANDLER = 2
UNW_FLAG_CHAININFO = 4
HANDLER_FLAGS = UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER
UNWIND_VERSIONS = (1, 2)


@dataclass(frozen=True)
class CScopeEntry:
    index: int
    begin: int
    end: int
    handler: int
    jump_target: int


@dataclass(frozen=True)
class ScopeTable:
    va: int
    count: int
    entries: tuple[CScopeEntry, ...]
    truncated: bool = False


@dataclass(frozen=True)
class UnwindInfo:
    va: int
    version: int
    flags: int
    size_of_prolog: int
    count_of_codes: int
    frame_register: int
    frame_offset: int
    handler: int | None = None
    chain: tuple[int, int, int] | None = None
    scope: ScopeTable | None = None
    extent: int = 4

    @property
    def has_handler(self):
        return self.handler is not None

    @property
    def is_chained(self):
        return self.chain is not None


@dataclass(frozen=True)
class RuntimeFunction:
    index: int
    begin: int
    end: int
    unwind_va: int
    unwind: UnwindInfo | None = None
    primary: int | None = None

    @property
    def is_funlet(self):
        return self.primary is not None and self.primary != self.begin


@dataclass
class UnwindTable:
    directory_va: int
    directory_size: int
    records: tuple[RuntimeFunction, ...] = ()
    problems: tuple[str, ...] = ()
    directory_section: str | None = None
    _begins: list[int] = field(init=False, repr=False)
    _ends: list[int] = field(init=False, repr=False)

    def __post_init__(self):
        self.records = tuple(sorted(self.records, key=lambda record: (record.begin, record.end)))
        self._begins = [record.begin for record in self.records]
        self._ends = []
        maximum = 0
        for record in self.records:
            maximum = max(maximum, record.end)
            self._ends.append(maximum)

    def by_begin(self):
        result = {}
        for record in self.records:
            result.setdefault(record.begin, record)
        return result

    def coverage(self, address):
        index = bisect_right(self._begins, address) - 1
        while index >= 0 and self._ends[index] > address:
            record = self.records[index]
            if address < record.end:
                return record
            index -= 1
        return None

    def primaries(self):
        return tuple(record for record in self.records if record.primary == record.begin)

    def funlets(self):
        return tuple(record for record in self.records if record.is_funlet)


def _read(image, address, size):
    if size == 0:
        return b""
    section = image.section_for_va(address)
    if section is None or size < 0:
        return None
    backed_end = min(section.end, section.va + section.rsize)
    if address + size > backed_end:
        return None
    data = image.read_va(address, size)
    return data if data is not None and len(data) == size else None


def parse_scope_table(image, table_va, *, image_base, limit=4096):
    header = _read(image, table_va, 4)
    if header is None:
        return None
    declared, = struct.unpack("<I", header)
    count = min(declared, max(0, limit))
    body = _read(image, table_va + 4, count * 16)
    if body is None:
        lower, upper = 0, count
        while lower < upper:
            middle = (lower + upper + 1) // 2
            if _read(image, table_va + 4, middle * 16) is None:
                upper = middle - 1
            else:
                lower = middle
        count = lower
        body = _read(image, table_va + 4, count * 16)
    entries = []
    for index, (begin, end, handler, jump) in enumerate(struct.iter_unpack("<IIII", body)):
        entries.append(CScopeEntry(
            index, image_base + begin, image_base + end,
            handler if handler in (0, 1, 0xffffffff) else image_base + handler,
            image_base + jump if jump else 0))
    return ScopeTable(table_va, count, tuple(entries), count != declared)


def parse_unwind_info(image, info_va, *, image_base, parse_scope=True):
    header = _read(image, info_va, 4)
    if header is None:
        return None
    version, flags = header[0] & 7, header[0] >> 3
    if version not in UNWIND_VERSIONS or flags not in (0, 1, 2, 3, 4):
        return None
    count = header[2]
    after_codes = 4 + 2 * (count + (count & 1))
    tail_size = 12 if flags == UNW_FLAG_CHAININFO else (4 if flags & HANDLER_FLAGS else 0)
    extent = after_codes + tail_size
    data = _read(image, info_va, extent)
    if data is None:
        return None
    handler = chain = scope = None
    if flags == UNW_FLAG_CHAININFO:
        begin, end, unwind = struct.unpack_from("<III", data, after_codes)
        if not begin or end <= begin or not unwind:
            return None
        chain = (image_base + begin, image_base + end, image_base + unwind)
    elif flags & HANDLER_FLAGS:
        handler_rva, = struct.unpack_from("<I", data, after_codes)
        handler = image_base + handler_rva if handler_rva else None
        if handler is not None and parse_scope:
            scope = parse_scope_table(image, info_va + extent, image_base=image_base)
            if scope is not None:
                extent += 4 + 16 * scope.count
    return UnwindInfo(info_va, version, flags, header[1], count, header[3] & 15,
                      header[3] >> 4, handler, chain, scope, extent)


def parse_unwind_table(image, *, image_base=None, parse_scope=True, with_unwind=True):
    base = image.image_base if image_base is None else image_base
    if not getattr(image, "is64", False) or getattr(image, "machine", 0x8664) != 0x8664:
        return UnwindTable(0, 0, problems=("not an AMD64 PE32+ image",))
    directories = getattr(image, "directories", ())
    if len(directories) <= 3 or not all(directories[3]):
        return UnwindTable(0, 0, problems=("no exception directory",))
    rva, size = directories[3]
    address = base + rva
    section = image.section_for_va(address)
    section_name = section.name if section is not None else None
    if size % 12 or size // 12 > 1000000:
        return UnwindTable(address, size, problems=("invalid exception directory size",),
                           directory_section=section_name)
    data = _read(image, address, size)
    if data is None:
        return UnwindTable(address, size, problems=("exception directory is not file-backed",),
                           directory_section=section_name)
    problems, records = [], []
    for index, (begin, end, unwind) in enumerate(struct.iter_unpack("<III", data)):
        if begin == end == unwind == 0:
            continue
        if end <= begin or not begin:
            problems.append(f"record {index}: invalid function range")
            continue
        parsed = (parse_unwind_info(image, base + unwind, image_base=base, parse_scope=parse_scope)
                  if unwind and with_unwind else None)
        if unwind and with_unwind and parsed is None:
            problems.append(f"record {index}: invalid or truncated UNWIND_INFO")
        records.append(RuntimeFunction(index, base + begin, base + end,
                                       base + unwind if unwind else 0, parsed))
    lookup = {(record.begin, record.end, record.unwind_va): record for record in records}
    folded = []
    for record in records:
        current, seen = record, set()
        primary = record.begin if record.unwind is not None else None
        for depth in range(33):
            key = (current.begin, current.end, current.unwind_va)
            if key in seen:
                problems.append(f"record {record.index}: chain cycle")
                primary = None
                break
            seen.add(key)
            if current.unwind is None:
                primary = None
                break
            chain = current.unwind.chain
            if chain is None:
                primary = current.begin
                break
            if depth == 32 or chain not in lookup:
                problems.append(f"record {record.index}: unresolved chain target or depth limit")
                primary = None
                break
            current = lookup[chain]
        folded.append(replace(record, primary=primary))
    return UnwindTable(address, size, tuple(folded), tuple(problems), section_name)

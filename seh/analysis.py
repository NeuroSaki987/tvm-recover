"""Validated scope boundaries and unpromoted metadata root proposals."""

from collections import Counter
import struct

from .unwind import _read


def _c_handler(image, address):
    seen = set()
    for _ in range(8):
        if address in seen or not _executable(image, address):
            return False
        seen.add(address)
        instruction = _read(image, address, 6)
        if instruction is None:
            return False
        if instruction[:2] == b"\xff\x25":
            slot = address + 6 + struct.unpack_from("<i", instruction, 2)[0]
            imported = getattr(image, "imports", {}).get(slot)
            return imported is not None and imported[1] in (
                "__C_specific_handler", "_C_specific_handler")
        elif instruction[0] == 0xe9:
            address = address + 5 + struct.unpack_from("<i", instruction, 1)[0]
        else:
            return False
    return False


def _executable(image, address):
    section = image.section_for_va(address)
    return section is not None and section.executable


class Legality:
    def __init__(self, image, table):
        self.image, self.table = image, table
        self.refused = Counter()

    def classify(self, address):
        if address in (0, 1, 0xffffffff):
            return "scope-handler-constant"
        section = self.image.section_for_va(address)
        if section is None:
            return "outside-image"
        if not section.executable:
            return f"non-exec:{section.name}"
        record = self.table.coverage(address)
        if record is not None:
            return "unwind-begin" if address == record.begin else "unwind-body"
        return f"exec-no-unwind:{section.name}"

    def accept(self, address, *, why):
        verdict = self.classify(address)
        if verdict in ("unwind-begin", "unwind-body"):
            return True
        self.refused[f"{why}:{verdict}"] += 1
        return False


def valid_scope_tables(image, table):
    kept, rejected = [], 0
    for record in table.records:
        info = record.unwind
        if info is None or info.scope is None or not info.scope.entries:
            continue
        valid = not info.scope.truncated and _c_handler(image, info.handler)
        for entry in info.scope.entries:
            covering = table.coverage(entry.begin)
            section = image.section_for_va(entry.begin)
            valid = valid and (
                covering is not None and entry.begin < entry.end <= covering.end
                and section is not None and section.executable
                and entry.end <= section.end)
        if valid:
            kept.append((record, info.scope))
        else:
            rejected += 1
    return kept, rejected


def code_anchors(image, table):
    legal, anchors = Legality(image, table), {}
    kept, _ = valid_scope_tables(image, table)
    for record, scope in kept:
        for entry in scope.entries:
            for name, address in (("scope-begin", entry.begin), ("scope-end", entry.end),
                                  ("scope-jump", entry.jump_target)):
                if legal.accept(address, why=name):
                    anchors.setdefault(address, f"{name}:{record.begin:#x}")
    return anchors


def root_candidates(image, table):
    """Return raw scope proposals, without promoting them to VM roots."""
    section = image.section_by_name(".tvm0")
    if section is None:
        return {}, {}
    families = {name: set() for name in ("handler", "jump", "begin", "end")}
    legal = Legality(image, table)
    for record in table.records:
        info = record.unwind
        if info is None or info.scope is None:
            continue
        for entry in info.scope.entries:
            for name, address in (("handler", entry.handler), ("jump", entry.jump_target),
                                  ("begin", entry.begin), ("end", entry.end)):
                if section.va <= address < section.end:
                    families[name].add(address)
                    legal.accept(address, why=name)
    return {name: sorted(values) for name, values in families.items()}, dict(legal.refused)


def scope_classify(image, table, address):
    return Legality(image, table).classify(address)


def summary(image, table):
    candidates, _ = root_candidates(image, table)
    kept, rejected = valid_scope_tables(image, table)
    return {
        "directory_section": table.directory_section,
        "runtime_functions": len(table.records),
        "funlets": len(table.funlets()),
        "scope_tables": len(kept),
        "scope_tables_rejected": rejected,
        "scope_entries": sum(scope.count for _, scope in kept),
        "candidates": {name: len(values) for name, values in candidates.items()},
        "problems": list(table.problems),
    }

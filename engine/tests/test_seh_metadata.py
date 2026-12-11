import importlib
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core import sehl
from core.entries import _anchors, analyze_entries
from seh import analysis, unwind

BASE = 0x140000000


class Image:
    def __init__(self):
        self.image_base = BASE
        self.is64 = True
        self.machine = 0x8664
        self.entry_point = 0
        self.pdata = []
        self.directories = [(0, 0)] * 4
        self.imports = {BASE + 0x4000: ("ntdll.dll", "__C_specific_handler")}
        self.sections = [
            SimpleNamespace(name=".text", va=BASE + 0x1000, end=BASE + 0x2000,
                            rsize=0x1000, executable=True),
            SimpleNamespace(name=".tvm0", va=BASE + 0x3000, end=BASE + 0x4000,
                            rsize=0x1000, executable=True),
            SimpleNamespace(name=".rdata", va=BASE + 0x4000, end=BASE + 0x8000,
                            rsize=0x4000, executable=False),
        ]
        self.memory = {}

    def put(self, rva, data):
        self.memory.update({BASE + rva + offset: value for offset, value in enumerate(data)})

    def read_va(self, address, size):
        if any(address + offset not in self.memory for offset in range(size)):
            return None
        return bytes(self.memory[address + offset] for offset in range(size))

    def section_for_va(self, address):
        return next((section for section in self.sections
                     if section.va <= address < section.end), None)

    def section_by_name(self, name):
        return next((section for section in self.sections if section.name == name), None)

    def directory(self, records):
        self.put(0x3800, b"".join(struct.pack("<III", *record) for record in records))
        self.directories[3] = (0x3800, len(records) * 12)


def info(flags=0, codes=0, tail=b"", version=1):
    return bytes([(flags << 3) | version, 7, codes, 0x85]) + b"\0\0" * (
        codes + (codes & 1)) + tail


def scoped_image(entries=((0x1000, 0x1010, 1, 0x1020),), handler=0x1070):
    image = Image()
    scope = struct.pack("<I", len(entries)) + b"".join(
        struct.pack("<IIII", *entry) for entry in entries)
    image.put(0x5000, info(1, 3, struct.pack("<I", handler) + scope))
    image.put(0x1070, b"\xff\x25" + struct.pack("<i", 0x4000 - 0x1076))
    image.directory([(0x1000, 0x1100, 0x5000)])
    return image


def test_padded_codes_handler_and_scope_offsets():
    image = scoped_image()
    parsed = unwind.parse_unwind_table(image)
    record, = parsed.records
    assert parsed.directory_section == ".tvm0"
    assert record.unwind.handler == BASE + 0x1070
    assert record.unwind.scope.va == BASE + 0x5010
    entry, = record.unwind.scope.entries
    assert (entry.begin, entry.end, entry.handler, entry.jump_target) == (
        BASE + 0x1000, BASE + 0x1010, 1, BASE + 0x1020)


@pytest.mark.parametrize("version", [0, 3, 7])
def test_invalid_versions_are_not_unwind_metadata(version):
    image = Image()
    image.put(0x5000, info(version=version))
    assert unwind.parse_unwind_info(image, BASE + 0x5000, image_base=BASE) is None


@pytest.mark.parametrize("flags", [5, 6, 7, 8, 16])
def test_invalid_or_conflicting_flags_are_rejected(flags):
    image = Image()
    image.put(0x5000, info(flags, tail=b"\0" * 16))
    assert unwind.parse_unwind_info(image, BASE + 0x5000, image_base=BASE) is None


def test_missing_unwind_code_bytes_are_not_accepted():
    image = Image()
    image.put(0x5000, bytes([1, 0, 3, 0]))
    assert unwind.parse_unwind_info(image, BASE + 0x5000, image_base=BASE) is None


def test_zero_scope_targets_are_not_rebased_into_image_addresses():
    image = scoped_image(((0x1000, 0x1010, 0, 0),))
    entry, = unwind.parse_unwind_table(image).records[0].unwind.scope.entries
    assert entry.handler == entry.jump_target == 0


def test_truncated_scope_is_reported_but_never_used_as_anchor():
    image = scoped_image()
    image.put(0x5010, struct.pack("<I", 100000))
    table = unwind.parse_unwind_table(image)
    assert table.records[0].unwind.scope.truncated
    assert analysis.code_anchors(image, table) == {}


@pytest.mark.parametrize("entry", [
    (0x1000, 0x1000, 1, 0x1020),
    (0x1010, 0x1000, 1, 0x1020),
    (0x1000, 0x9000, 1, 0x1020),
    (0x1080, 0x3010, 1, 0x1020),
])
def test_entire_scope_region_must_be_covered(entry):
    image = scoped_image((entry,))
    image.put(0x5100, info())
    image.directory([(0x1000, 0x1100, 0x5000), (0x3000, 0x3100, 0x5100)])
    assert analysis.code_anchors(image, unwind.parse_unwind_table(image)) == {}


def test_unknown_language_handler_data_is_not_used_as_c_scope():
    image = scoped_image(handler=0x1050)
    assert analysis.code_anchors(image, unwind.parse_unwind_table(image)) == {}


def test_scope_metadata_adds_decode_anchors_without_promoting_roots():
    image = scoped_image()
    anchors = analysis.code_anchors(image, unwind.parse_unwind_table(image))
    assert set(anchors) == {BASE + 0x1000, BASE + 0x1010, BASE + 0x1020}
    assert BASE + 1 not in anchors
    assert BASE + 0x1010 in _anchors(image)
    assert analyze_entries(image).candidates == ()


def test_chained_function_folds_to_the_primary():
    image = Image()
    image.put(0x5000, info())
    image.put(0x5100, info(4, 1, struct.pack("<III", 0x1000, 0x1100, 0x5000)))
    image.directory([(0x3000, 0x3100, 0x5100), (0x1000, 0x1100, 0x5000)])
    table = unwind.parse_unwind_table(image)
    assert table.coverage(BASE + 0x3000).primary == BASE + 0x1000
    assert table.coverage(BASE + 0x3000).is_funlet


def test_chain_cycle_is_unresolved_and_reported():
    image = Image()
    image.put(0x5000, info(4, tail=struct.pack("<III", 0x3000, 0x3100, 0x5100)))
    image.put(0x5100, info(4, tail=struct.pack("<III", 0x1000, 0x1100, 0x5000)))
    image.directory([(0x1000, 0x1100, 0x5000), (0x3000, 0x3100, 0x5100)])
    table = unwind.parse_unwind_table(image)
    assert all(record.primary is None for record in table.records)
    assert any("cycle" in problem for problem in table.problems)


def test_coverage_handles_nested_runtime_ranges():
    outer = unwind.RuntimeFunction(0, 100, 200, 0)
    inner = unwind.RuntimeFunction(1, 120, 130, 0)
    table = unwind.UnwindTable(0, 24, (outer, inner))
    assert table.coverage(150) == outer
    assert table.coverage(200) is None


@pytest.mark.parametrize("kind", ["missing", "pe32", "arm64", "truncated"])
def test_unusable_directories_degrade_with_diagnostics(kind):
    image = scoped_image()
    if kind == "missing":
        image.directories = []
    elif kind == "pe32":
        image.is64 = False
    elif kind == "arm64":
        image.machine = 0xaa64
    else:
        image.directories[3] = (0x3800, 24)
    table = unwind.parse_unwind_table(image)
    assert not table.records
    assert table.problems


def test_environment_switch_disables_cached_metadata(monkeypatch):
    image = scoped_image()
    monkeypatch.delenv("TVM_SEH", raising=False)
    assert sehl.code_anchors(image)
    monkeypatch.setenv("TVM_SEH", "0")
    assert sehl.code_anchors(image) == {}
    assert sehl.classify(image, BASE + 0x1000) is None


def test_entry_analysis_cache_keeps_enabled_and_disabled_results_separate(monkeypatch):
    image = scoped_image()
    image.put(0x1000, b"\xcc" * 0x1000)
    image.put(0x1070, b"\xff\x25" + struct.pack("<i", 0x4000 - 0x1076))
    image.put(0x1010, b"\xe9" + struct.pack("<i", 0x3000 - 0x1015))
    monkeypatch.delenv("TVM_SEH", raising=False)
    enabled, = analyze_entries(image).candidates
    assert enabled.status == "validated"
    assert any(reason.startswith("scope-end:") for reason in enabled.provenance)
    monkeypatch.setenv("TVM_SEH", "false")
    disabled, = analyze_entries(image).candidates
    assert disabled.status == "unproven"
    assert disabled.target == enabled.target


def test_c_handler_import_thunk_is_recognized():
    image = scoped_image(handler=0x1070)
    image.put(0x1070, b"\xff\x25" + struct.pack("<i", 0x4000 - 0x1076))
    assert analysis.code_anchors(image, unwind.parse_unwind_table(image))


def test_handler_must_start_in_executable_memory():
    image = scoped_image(handler=0x4000)
    assert analysis.code_anchors(image, unwind.parse_unwind_table(image)) == {}


def test_direct_jump_to_import_data_is_not_a_handler_thunk():
    image = scoped_image()
    image.put(0x1070, b"\xe9" + struct.pack("<i", 0x4000 - 0x1075) + b"\xcc")
    assert analysis.code_anchors(image, unwind.parse_unwind_table(image)) == {}


def test_indirect_slot_bytes_are_not_decoded_as_handler_code():
    image = scoped_image()
    image.put(0x1070, b"\xff\x25" + struct.pack("<i", 0x4100 - 0x1076))
    image.put(0x4100, b"\xe9" + struct.pack("<i", 0x4000 - 0x4105) + b"\xcc")
    assert analysis.code_anchors(image, unwind.parse_unwind_table(image)) == {}


def test_scope_cannot_cross_nonexecutable_gap_inside_runtime_range():
    image = scoped_image(((0x1080, 0x3010, 1, 0x1020),))
    image.directory([(0x1000, 0x3100, 0x5000)])
    table = unwind.parse_unwind_table(image)
    assert table.records[0].unwind.scope.entries
    assert analysis.code_anchors(image, table) == {}


def test_missing_optional_module_and_malformed_image_do_not_break_engine(monkeypatch):
    sehl._load_module.cache_clear()
    original = importlib.import_module

    def absent(name, *args, **kwargs):
        if name == "seh":
            raise ImportError("optional package unavailable")
        return original(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(importlib, "import_module", absent)
        assert sehl.code_anchors(Image()) == {}
    sehl._load_module.cache_clear()
    assert sehl.code_anchors(object()) == {}

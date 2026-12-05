import pytest

from core.callsum import import_region
from core.expr import Arena
from core.lift64 import Lifter
from core.mach import Machine
from tests.test_state_repair import stub_image


def call_state(symbol, enabled=True):
    arena = Arena()
    machine = Machine(arena, 0x10000)
    machine.call_memory_model = enabled
    image = stub_image(imports={0x4000: ("ntoskrnl.exe", symbol)})
    lifter = Lifter(image, machine, arena, 0x1000, 0x2000)
    return arena, machine, lifter


@pytest.mark.parametrize(("name", "arguments", "regions"), [
    ("ZwOpenFile", {"rcx": 0x9000, "r9": 0x9100},
     [(0x9000, 0x9008), (0x9100, 0x9110)]),
    ("ZwCreateSection", {"rcx": 0x9000}, [(0x9000, 0x9008)]),
    ("MmMapViewInSystemSpace", {"rdx": 0x9000, "r8": 0x9100},
     [(0x9000, 0x9008), (0x9100, 0x9108)]),
    ("ObReferenceObjectByHandle", {"stack4": 0x9000, "stack5": 0},
     [(0x9000, 0x9008)]),
    ("RtlImageDirectoryEntryToData", {"r9": 0x9000}, [(0x9000, 0x9004)]),
    ("ZwOpenFile", {"rcx": 0x9000, "r9": None}, [(0x9000, 0x9008)]),
])
def test_kernel_output_regions(name, arguments, regions):
    assert import_region(f"ntoskrnl.exe!{name}", arguments) == regions


def test_unknown_and_read_only_imports_remain_distinct():
    assert import_region("unknown!unknown", {}) is None
    assert import_region("KERNEL32.dll!GetTickCount", {}) == []
    assert import_region("ADVAPI32.dll!InitializeSecurityDescriptor",
                         {"rcx": 0x9000}) == [(0x9000, 0x9028)]


@pytest.mark.parametrize("enabled", [False, True])
def test_open_file_forgets_both_outputs_and_preserves_unrelated_bytes(enabled):
    arena, machine, lifter = call_state("ZwOpenFile", enabled)
    machine.set_reg("rcx", arena.const(0x9000, 64), 64)
    machine.set_reg("r9", arena.const(0x9100, 64), 64)
    for address in (0x9000, 0x9100, 0x9108, 0x9200):
        machine.store(arena.const(address, 64), arena.const(23, 64), 8, 1)
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    for address in (0x9000, 0x9100, 0x9108, 0x9200):
        value = machine.load(arena.const(address, 64), 8, 2, lambda _: None)
        assert arena.as_const(value) == (None if enabled and address != 0x9200 else 23)


@pytest.mark.parametrize("enabled", [False, True])
def test_symbolic_output_invalidates_possible_aliases_only_when_enabled(enabled):
    arena, machine, lifter = call_state("ZwOpenFile", enabled)
    machine.set_reg("rcx", arena.const(0x9000, 64), 64)
    machine.store(arena.const(0x9200, 64), arena.const(23, 64), 8, 1)
    pointer = arena.opaque("other_pointer", 64)
    machine.store(pointer, arena.const(31, 64), 8, 1)
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    value = machine.load(pointer, 8, 2, lambda _: None)
    assert arena.as_const(value) == (None if enabled else 31)
    value = machine.load(arena.const(0x9200, 64), 8, 2, lambda _: None)
    assert arena.as_const(value) is None


@pytest.mark.parametrize("bump", [False, True])
@pytest.mark.parametrize("symbol", ["ZwOpenFile", "InitializeSecurityDescriptor"])
def test_symbolic_output_forgets_concrete_memory_and_respects_version_switch(bump, symbol):
    arena, machine, lifter = call_state(symbol)
    if symbol == "InitializeSecurityDescriptor":
        lifter.imports[0x4000] = ("ADVAPI32.dll", symbol)
    machine.call_bump_version = bump
    machine.store(arena.const(0x9200, 64), arena.const(23, 64), 8, 1)
    version = machine.mem_version
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    value = machine.load(arena.const(0x9200, 64), 8, 2, lambda _: None)
    assert arena.as_const(value) is None
    assert (machine.mem_version != version) == bump


@pytest.mark.parametrize("optional", [0, 0x9100])
def test_stack_outputs_are_captured_before_any_output_is_invalidated(optional):
    arena, machine, lifter = call_state("ObReferenceObjectByHandle")
    machine.store(arena.const(0x10020, 64), arena.const(0x10028, 64), 8, 1)
    machine.store(arena.const(0x10028, 64), arena.const(optional, 64), 8, 1)
    machine.store(arena.const(0x9100, 64), arena.const(23, 64), 8, 1)
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    value = machine.load(arena.const(0x10028, 64), 8, 2, lambda _: None)
    assert arena.as_const(value) is None
    value = machine.load(arena.const(0x9100, 64), 8, 2, lambda _: None)
    assert arena.as_const(value) == (23 if optional == 0 else None)


def test_four_byte_output_preserves_adjacent_bytes():
    arena, machine, lifter = call_state("RtlImageDirectoryEntryToData")
    machine.set_reg("r9", arena.const(0x9000, 64), 64)
    machine.store(arena.const(0x9000, 64), arena.const(0x1234567800000000, 64), 8, 1)
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    assert arena.as_const(machine.load(arena.const(0x9000, 64), 4, 2, lambda _: None)) is None
    assert arena.as_const(machine.load(arena.const(0x9004, 64), 4, 2, lambda _: None)) == 0x12345678


def test_module_names_are_case_insensitive_but_symbols_remain_exact():
    assert import_region("NTOSKRNL.EXE!ZwCreateSection",
                         {"rcx": 0x9000}) == [(0x9000, 0x9008)]
    assert import_region("advapi32.DLL!InitializeSecurityDescriptor",
                         {"rcx": 0x9000}) == [(0x9000, 0x9028)]
    assert import_region("NTOSKRNL.EXE!zwcreatesection", {"rcx": 0x9000}) is None


def test_uppercase_kernel_module_still_invalidates_stack_output():
    arena, machine, lifter = call_state("ObReferenceObjectByHandle")
    lifter.imports[0x4000] = ("NTOSKRNL.EXE", "ObReferenceObjectByHandle")
    machine.store(arena.const(0x10020, 64), arena.const(0x9000, 64), 8, 1)
    machine.store(arena.const(0x10028, 64), arena.const(0, 64), 8, 1)
    machine.store(arena.const(0x9000, 64), arena.const(23, 64), 8, 1)
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    assert arena.as_const(machine.load(arena.const(0x9000, 64), 8, 2, lambda _: None)) is None

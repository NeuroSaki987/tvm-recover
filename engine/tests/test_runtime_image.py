import struct

from core.explore import Recoverer
from core.expr import Arena
from core.lift64 import Lifter
from core.mach import Machine
from core.peimg import PeImage, Section


def runtime_image(code):
    image = PeImage.__new__(PeImage)
    image.path = "<runtime-image-fixture>"
    image.is64 = True
    image.machine = 0x8664
    image.image_base = 0
    image.entry_point = 0x1000
    image.directories = []
    image.data = code.ljust(0x200, b"\xcc") + b"\0" * 0x10
    image.sections = [
        Section(".tvm0", 0x1000, 0x200, 0, 0x200, 0x60000020, 0),
        Section(".data", 0x1200, 0x200, 0x200, 0x10, 0xc0000040, 1),
    ]
    image._starts = [(section.va, section) for section in image.sections]
    image._by_name = {section.name: section for section in image.sections}
    image._imports = {}
    image._pdata = []
    image._loader_bound = []
    return image


def test_bss_initial_zero_does_not_remove_runtime_branch():
    code = b"\x80\x3d" + struct.pack("<i", 0x1220 - 0x1007) + b"\0"
    image = runtime_image(code + bytes.fromhex("74 06 b8 01 00 00 00 c3 c3"))
    assert image.image_u8(0x1220) == 0
    recoverer = Recoverer(image, 0x1000, 0x1200, step_budget=100)
    graph = recoverer.recover(0x1000)
    block = graph.blocks[graph.entry]
    assert block.kind == "branch"
    assert {key.handler for key in block.succs} == {0x1009, 0x100f}


def test_explicit_runtime_store_takes_precedence_over_image_zero():
    image = runtime_image(bytes.fromhex("8a 05 1a 02 00 00"))
    arena = Arena()
    machine = Machine(arena, 0x10000)
    lifter = Lifter(image, machine, arena, 0x1000, 0x1200)
    machine.store(arena.const(0x1220, 64), arena.const(7, 8), 1, 0)
    assert lifter.step(0x1000)[0] == "next"
    assert arena.as_const(machine.reg("al", 8)) == 7


def test_read_must_stay_within_one_read_only_section():
    image = runtime_image(b"\xc3")
    assert not image.foldable(0x11fc, 8)
    assert image.foldable(0x11f8, 8)
    assert not image.foldable(0x1208, 8)
    assert not image.foldable(0x1220, 1)
    assert not image.foldable(0x13ff, 2)
    assert image.foldable(0x11ff, 0)


def test_stack_output_pointer_in_bss_is_runtime_unknown():
    image = runtime_image(b"\xc3")
    image._imports = {0x4000: ("ntoskrnl.exe", "ObReferenceObjectByHandle")}
    arena = Arena()
    machine = Machine(arena, 0x1200)
    lifter = Lifter(image, machine, arena, 0x1000, 0x1200)
    machine.store(arena.const(0x9000, 64), arena.const(23, 64), 8, 1)
    lifter._guest_call(None, 0x1100, 0x1106, 0x4000)
    assert arena.as_const(machine.load(arena.const(0x9000, 64), 8, 2, lambda _: None)) is None


def test_read_starting_in_gap_cannot_fold_bytes_from_writable_section():
    image = runtime_image(b"\xc3")
    image.sections[0] = Section(".tvm0", 0x1000, 0x100, 0, 0x100, 0x60000020, 0)
    image._starts = [(section.va, section) for section in image.sections]
    image._by_name = {section.name: section for section in image.sections}
    arena = Arena()
    machine = Machine(arena, 0x10000)
    lifter = Lifter(image, machine, arena, 0x1000, 0x1100)
    machine.store(arena.const(0x11fc, 64), arena.const(0x11223344, 32), 4, 1)
    assert not image.foldable(0x11fc, 8)
    assert image.foldable(0x11f8, 8)
    assert arena.as_const(lifter.load_at(arena.const(0x11fc, 64), 8, 2)) is None

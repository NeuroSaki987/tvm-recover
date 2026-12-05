import pytest

from core.expr import Arena
from core.lift64 import Lifter
from core.mach import Machine
from tests.test_state_repair import stub_image


def instruction_state(code, registers):
    arena = Arena()
    machine = Machine(arena, 0x10000)
    image = stub_image(image_bytes=lambda address, size: bytes.fromhex(code)
                       if address == 0x1000 else b"")
    lifter = Lifter(image, machine, arena, 0x1000, 0x2000)
    for name, value in registers.items():
        machine.set_reg(name, arena.const(value, 64), 64)
    return arena, machine, lifter


@pytest.mark.parametrize(("code", "registers", "quotient", "remainder"), [
    ("f7 f1", {"rax": 10, "rdx": 0, "rcx": 3}, 3, 1),
    ("48 f7 f1", {"rax": 10, "rdx": 1, "rcx": 3}, 0x5555555555555558, 2),
    ("f7 f9", {"rax": 0xfffffff9, "rdx": 0xffffffff, "rcx": 3}, 0xfffffffe, 0xffffffff),
    ("48 f7 f9", {"rax": 0xfffffffffffffff9, "rdx": 0xffffffffffffffff, "rcx": 3},
     0xfffffffffffffffe, 0xffffffffffffffff),
    ("66 f7 f9", {"rax": 0x112233445566fff9, "rdx": 0x887766554433ffff, "rcx": 0xfffd},
     0x1122334455660002, 0x887766554433ffff),
    ("66 f7 f1", {"rax": 0x112233445566000a, "rdx": 0x8877665544330000, "rcx": 3},
     0x1122334455660003, 0x8877665544330001),
    ("f6 f1", {"rax": 0x1122334455660104, "rdx": 0x8877665544332211, "rcx": 3},
     0x1122334455660256, 0x8877665544332211),
    ("f6 f9", {"rax": 0x112233445566fff9, "rdx": 0x8877665544332211, "rcx": 3},
     0x112233445566fffe, 0x8877665544332211),
])
def test_division_uses_the_architectural_dividend_and_result_registers(code, registers, quotient, remainder):
    arena, machine, lifter = instruction_state(code, registers)
    assert lifter.step(0x1000)[0] == "next"
    assert not lifter.boxed
    assert arena.as_const(machine.reg("rax", 64)) == quotient
    assert arena.as_const(machine.reg("rdx", 64)) == remainder
    assert {effect["flag"] for _, effect in lifter.local_effects} == {
        "cf", "pf", "af", "zf", "sf", "of",
    }
    for flag in ("cf", "pf", "af", "zf", "sf", "of"):
        assert arena.as_const(machine.flag(flag)) is None


@pytest.mark.parametrize(("code", "registers"), [
    ("f7 f1", {"rax": 7, "rdx": 0, "rcx": 0}),
    ("f6 f1", {"rax": 0x100, "rdx": 0, "rcx": 1}),
    ("f6 f9", {"rax": 0xff80, "rdx": 0, "rcx": 0xff}),
    ("f7 f1", {"rax": 0, "rdx": 1, "rcx": 1}),
    ("48 f7 f9", {"rax": 0x8000000000000000, "rdx": 0xffffffffffffffff,
                   "rcx": 0xffffffffffffffff}),
])
def test_divide_errors_remain_boxed_instead_of_producing_constants(code, registers):
    arena, machine, lifter = instruction_state(code, registers)
    assert lifter.step(0x1000)[0] == "next"
    assert lifter.boxed
    assert arena.as_const(machine.reg("rax", 8)) is None


@pytest.mark.parametrize("symbolic_register", ["rax", "rdx", "rcx"])
def test_symbolic_division_remains_boxed(symbolic_register):
    arena, machine, lifter = instruction_state("f7 f1", {"rax": 9, "rdx": 0, "rcx": 3})
    machine.set_reg(symbolic_register, arena.opaque(symbolic_register, 64), 64)
    assert lifter.step(0x1000)[0] == "next"
    assert lifter.boxed
    assert arena.as_const(machine.reg("rax", 32)) is None


def test_division_reads_a_memory_operand_before_writing_results():
    arena, machine, lifter = instruction_state("f7 31", {"rax": 10, "rdx": 0, "rcx": 0x9000})
    machine.store(arena.const(0x9000, 64), arena.const(3, 32), 4, 0)
    assert lifter.step(0x1000)[0] == "next"
    assert not lifter.boxed
    assert arena.as_const(machine.reg("rax", 64)) == 3
    assert arena.as_const(machine.reg("rdx", 64)) == 1


@pytest.mark.parametrize(("code", "expected"), [
    ("8d 42 04", 0x5566778c),
    ("66 8d 42 04", 0xaabbccddeeff778c),
    ("48 8d 42 04", 0x112233445566778c),
])
def test_lea_truncates_to_the_destination_before_writing(code, expected):
    arena, machine, lifter = instruction_state(code, {
        "rax": 0xaabbccddeeff0011, "rdx": 0x1122334455667788,
    })
    assert lifter.step(0x1000)[0] == "next"
    assert arena.as_const(machine.reg("rax", 64)) == expected

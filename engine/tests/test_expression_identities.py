import random

import pytest

from core.expr import Arena


def identity_pair(arena, rule, left, right, width):
    def binary(operator, first, second):
        return arena.bin(operator, first, second, width)

    complement = arena.un("not", right, width)
    if rule == "and_xor":
        return binary("and", left, binary("xor", left, right)), binary("and", left, complement)
    if rule == "or_xor":
        return binary("or", left, binary("xor", left, right)), binary("or", left, right)
    if rule == "sub_add":
        return binary("sub", binary("add", right, left), right), left
    if rule == "add_sub":
        return binary("add", binary("sub", left, right), right), left
    if rule == "sub_sub":
        return binary("sub", left, binary("sub", left, right)), right
    if rule == "sub_and":
        return binary("sub", left, binary("and", left, right)), binary("and", left, complement)
    if rule == "or_and_xor":
        return binary("and", binary("or", left, right), binary("xor", left, right)), binary("xor", left, right)
    if rule == "split_add":
        return binary("add", binary("and", left, right), binary("or", left, right)), binary("add", left, right)
    raise AssertionError(rule)


@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize("rule", [
    "and_xor", "or_xor", "sub_add", "add_sub", "sub_sub", "sub_and",
    "or_and_xor", "split_add",
])
def test_reducing_identities_are_exact_and_canonical(rule, width):
    arena = Arena()
    left = arena.opaque("left", width)
    right = arena.opaque("right", width)
    expression, reduced = identity_pair(arena, rule, left, right, width)
    mask = (1 << width) - 1
    randomizer = random.Random(20261205)
    assignments = [(0, 0), (0, mask), (mask, 0), (mask, mask), (1, mask)]
    assignments += [(randomizer.getrandbits(width), randomizer.getrandbits(width))
                    for _ in range(100)]
    for left_value, right_value in assignments:
        environment = {left: left_value, right: right_value}
        expected = {
            "and_xor": left_value & (left_value ^ right_value),
            "or_xor": left_value | (left_value ^ right_value),
            "sub_add": (right_value + left_value) - right_value,
            "add_sub": (left_value - right_value) + right_value,
            "sub_sub": left_value - (left_value - right_value),
            "sub_and": left_value - (left_value & right_value),
            "or_and_xor": (left_value | right_value) & (left_value ^ right_value),
            "split_add": (left_value & right_value) + (left_value | right_value),
        }[rule] & mask
        assert arena.eval_exact(expression, environment) == (expected, True)
        assert arena.eval_exact(reduced, environment) == (expected, True)
    assert expression == reduced


@pytest.mark.parametrize("width", [8, 16, 32, 64])
@pytest.mark.parametrize("operator", ["add", "or", "xor"])
@pytest.mark.parametrize("constant_first", [False, True])
def test_nested_constants_collapse_with_modular_arithmetic(width, operator, constant_first):
    arena = Arena()
    symbol = arena.opaque("symbol", width)
    mask = (1 << width) - 1
    first_value, second_value = mask - 1, 7
    first, second = arena.const(first_value, width), arena.const(second_value, width)
    operands = (first, symbol) if constant_first else (symbol, first)
    nested = arena.bin(operator, arena.bin(operator, *operands, width), second, width)
    combined = {"add": first_value + second_value,
                "or": first_value | second_value,
                "xor": first_value ^ second_value}[operator]
    assert nested == arena.bin(operator, symbol, arena.const(combined & mask, width), width)
    for symbol_value in (0, 1, mask >> 1, mask):
        expected = {"add": symbol_value + first_value + second_value,
                    "or": symbol_value | first_value | second_value,
                    "xor": symbol_value ^ first_value ^ second_value}[operator] & mask
        assert arena.eval_exact(nested, {symbol: symbol_value}) == (expected, True)


@pytest.mark.parametrize("width", [16, 32, 64])
def test_known_zero_upper_bits_remove_a_dead_mask(width):
    arena = Arena()
    narrow = arena.opaque("narrow", 8)
    value = arena.zext(narrow, width)
    upper_mask = arena.const(((1 << width) - 1) ^ 0xff, width)
    assert arena.as_const(arena.bin("and", value, upper_mask, width)) == 0


def test_unrelated_terms_and_live_mask_bits_are_preserved():
    arena = Arena()
    left, right, other = [arena.opaque(name, 32) for name in ("left", "right", "other")]
    expression = arena.bin("sub", arena.bin("add", left, right, 32), other, 32)
    assert arena.eval_exact(expression, {left: 11, right: 7, other: 3}) == (15, True)
    masked = arena.bin("and", left, arena.const(1, 32), 32)
    assert arena.eval_exact(masked, {left: 3}) == (1, True)
    assert arena.eval_exact(masked, {left: 2}) == (0, True)


def test_complement_reuses_shared_subgraphs_instead_of_expanding_them_repeatedly():
    class CountingArena(Arena):
        def __init__(self):
            super().__init__()
            self.unary_calls = 0

        def un(self, operator, operand, width):
            self.unary_calls += 1
            return super().un(operator, operand, width)

    arena = CountingArena()
    symbol = arena.opaque("symbol", 32)
    base = arena.opaque("base", 32)
    shared = base
    environment = {symbol: 0xaaaaaaaa, base: 0x55555555}
    for index in range(12):
        first, second = [arena.opaque(f"{side}{index}", 32) for side in ("first", "second")]
        environment.update({first: 0, second: 0})
        left = arena.bin("or", shared, first, 32)
        right = arena.bin("or", shared, second, 32)
        shared = arena.bin("and", left, right, 32)
    expression = arena.bin("and", symbol, arena.bin("xor", symbol, shared, 32), 32)
    assert arena.eval_exact(expression, environment) == (0xaaaaaaaa, True)
    assert arena.unary_calls < 1000

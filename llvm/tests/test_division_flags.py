import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import guestir
import interp
import lower_llvm
import whole


@pytest.mark.parametrize("flag", ["cf", "pf", "af", "zf", "sf", "of"])
def test_division_flags_remain_undefined_in_the_listing_parser(flag):
    name = f"div_undefined_{flag}#3"
    assert guestir.parse_expr(name) == ("undef", name)


def division_flag_branches():
    return guestir.parse_listing("""; devirtualized 0x100
0x100@ctx0x200: [branch] ; #0
    ; branch condition: div_undefined_cf#1   ; successor when 0: 0x120@ctx0x200   ; successor when 1: 0x110@ctx0x200
    -> 0x120@ctx0x200, 0x110@ctx0x200
0x110@ctx0x200: [branch] ; #1
    ; branch condition: div_undefined_of#1   ; successor when 0: 0x130@ctx0x200   ; successor when 1: 0x140@ctx0x200
    -> 0x130@ctx0x200, 0x140@ctx0x200
0x120@ctx0x200: [return] ; #2
    -> return
0x130@ctx0x200: [return] ; #3
    -> return
0x140@ctx0x200: [return] ; #4
    -> return
""")


@pytest.mark.parametrize(("carry", "overflow", "visited"), [
    (0, 0, [0, 2]), (1, 0, [0, 1, 3]), (1, 1, [0, 1, 4]),
])
def test_division_flag_branches_use_supplied_unknown_inputs(carry, overflow, visited):
    inputs = interp.Inputs(undef={
        "div_undefined_cf#1": carry, "div_undefined_of#1": overflow,
    })
    result = interp.run_function(division_flag_branches(), interp.Ctx(), interp.Mem(), inputs)
    assert result.finished
    assert not result.errors
    assert result.visited == visited


@pytest.mark.parametrize("emitter", ["blocks", "whole", "chunked"])
def test_every_emitter_collects_distinct_division_branch_witnesses(emitter):
    from llvmlite import binding

    function = division_flag_branches()
    if emitter == "blocks":
        text, manifests = lower_llvm.emit_function(function)
    elif emitter == "whole":
        text, manifest = whole.emit_whole(function)
        manifests = [manifest]
    else:
        lines, manifest, uses = whole.emit_chunked(function, 1)
        text = "\n".join(lower_llvm._type_hint(uses) + lines)
        manifests = [manifest]
    for manifest in manifests:
        assert manifest["undef_table"] == ["div_undefined_cf#1", "div_undefined_of#1"]
    assert lower_llvm.hazard_lint(text) == []
    binding.parse_assembly(text).verify()


@pytest.mark.parametrize("chunked", [False, True])
def test_payload_shared_table_includes_bare_division_branch(tmp_path, monkeypatch, chunked):
    from llvmlite import binding
    import payload

    listing = tmp_path / "division.txt"
    listing.write_text("""; devirtualized 0x100
0x100@ctx0x200: [branch] ; #0
    ; branch condition: div_undefined_cf#1   ; successor when 0: 0x120@ctx0x200   ; successor when 1: 0x110@ctx0x200
    -> 0x120@ctx0x200, 0x110@ctx0x200
0x110@ctx0x200: [return] ; #1
    -> return
0x120@ctx0x200: [return] ; #2
    -> return
""", encoding="utf-8")
    if chunked:
        monkeypatch.setattr(payload, "MAX_WHOLE_STATEMENTS", -1)
    result = payload.emit_module([listing], split=1 if chunked else 0)
    assert result["table"] == ["div_undefined_cf#1"]
    assert result["refusals"] == []
    assert len(result["manifests"]) == 1
    binding.parse_assembly(result["text"]).verify()

import ctypes
import sys
from pathlib import Path

import pytest
from llvmlite import binding

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import diff
import diff_whole
import guestir as G
import interp as I
import lower_llvm as L
import payload as P
import whole as W


def body_listing(expression="gs_base", bits=64, root=0x100):
    return f"""; devirtualized {root:#x}
; native bits: {bits}
{root:#x}@ctx0x200: [return] ; #0
    guest_rax_1 = {expression}   [ctx+0x00 = rax]   ; write to ctx @0x101
    -> return
"""


def branch_listing(name="gs_base#1", bits=64):
    return f"""; devirtualized 0x100
; native bits: {bits}
0x100@ctx0x200: [branch] ; #0
    ; branch condition: {name}   ; successor when 0: 0x120@ctx0x200   ; successor when 1: 0x110@ctx0x200
    -> 0x120@ctx0x200, 0x110@ctx0x200
0x110@ctx0x200: [return] ; #1
    guest_rax_1 = 0x55   [ctx+0x00 = rax]   ; write to ctx @0x111
    -> return
0x120@ctx0x200: [return] ; #2
    guest_rax_2 = 0xaa   [ctx+0x00 = rax]   ; write to ctx @0x121
    -> return
"""


@pytest.mark.parametrize("name", [
    "ctrl_cr0", "ctrl_cr8", "ctrl_cr123", "ctrl_dr7",
    "fs_base", "gs_base", "fs_base#0", "gs_base#17",
])
def test_exact_input_names_have_an_independent_64_bit_op(name):
    expression = G.parse_expr(name)
    assert expression == ("input64", name)
    assert G.parse_expr(name + ":64") == expression
    function = G.parse_listing(body_listing(name))
    assert L.Widths(function.blocks[0]).width_of(expression, 8) == 64
    assert I.G_width_width(expression, 8, {}) == 64
    assert G.features(function.blocks[0])["input64"] == 1


@pytest.mark.parametrize("name", [
    "ctrl_cr", "ctrl_dr", "ctrl_cr8junk", "ctrl_cr8#1", "ctrl_crx",
    "ctrl_cr8_extra", "gs_base_extra", "gs_base#1junk", "gs_base#1#2",
    "gs_base#", "fs_base#x", "fs_base64", "something_else",
])
def test_unrecognized_names_are_refused(name):
    with pytest.raises((G.ParseError, L.HazardError)):
        L.emit_function(G.parse_listing(body_listing(name)))


@pytest.mark.parametrize("name", ["ctrl_cr8junk:64", "gs_base_extra:64", "gs_base#1junk:64"])
@pytest.mark.parametrize("emitter", ["blocks", "whole", "chunked"])
def test_unrecognized_bare_conditions_are_refused(name, emitter):
    function = G.parse_listing(branch_listing(name))
    with pytest.raises(L.HazardError):
        if emitter == "blocks":
            L.emit_function(function)
        elif emitter == "whole":
            W.emit_whole(function)
        else:
            W.emit_chunked(function, 1)


def test_input_width_cannot_be_relabelled_as_32_bits():
    with pytest.raises(G.ParseError):
        G.parse_expr("gs_base:32")
    with pytest.raises(G.ParseError):
        G.parse_listing(branch_listing("ctrl_cr8:32"))


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("shape", ["body", "bare-branch"])
@pytest.mark.parametrize("emitter", ["blocks", "whole", "chunked"])
def test_all_emitters_preserve_input64_and_verify(bits, shape, emitter):
    listing = body_listing(bits=bits) if shape == "body" else branch_listing(bits=bits)
    function = G.parse_listing(listing)
    name = "gs_base" if shape == "body" else "gs_base#1"
    if shape == "bare-branch":
        assert function.blocks[0].cond_width == 64
    if emitter == "blocks":
        text, manifests = L.emit_function(function)
    elif emitter == "whole":
        text, manifest = W.emit_whole(function)
        manifests = [manifest]
    else:
        lines, manifest, uses = W.emit_chunked(function, 1)
        text = "\n".join(L._type_hint(uses) + lines)
        manifests = [manifest]
    assert f"call i64 @tvm_input64(i32 0)" in text
    assert "declare i64 @tvm_input64(i32)" in text
    assert "@tvm_undef_flag" not in text
    assert any(name in manifest["input64_names"] for manifest in manifests)
    assert all(manifest["undef_table"] == [name] for manifest in manifests)
    assert L.hazard_lint(text) == []
    binding.parse_assembly(text).verify()


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("chunked", [False, True])
def test_payload_shares_indices_across_body_branch_and_legacy_flags(tmp_path, monkeypatch, bits, chunked):
    first = tmp_path / "body.txt"
    first.write_text(body_listing("ctrl_cr8 + zext64(flag_af)", bits=bits), encoding="utf-8")
    second = tmp_path / "branch.txt"
    second.write_text(branch_listing(bits=bits).replace("0x100", "0x300"), encoding="utf-8")
    if chunked:
        monkeypatch.setattr(P, "MAX_WHOLE_STATEMENTS", -1)
    module = P.emit_module([first, second], split=1 if chunked else 0)
    assert module["refusals"] == []
    assert module["table"] == ["ctrl_cr8", "flag_af", "gs_base#1"]
    assert module["input64_names"] == ["ctrl_cr8", "gs_base#1"]
    assert "call i64 @tvm_input64(i32 0)" in module["text"]
    assert "call i64 @tvm_input64(i32 2)" in module["text"]
    assert "call i32 @tvm_undef_flag(i32 1)" in module["text"]
    assert len(module["manifests"]) == 2
    binding.parse_assembly(module["text"]).verify()
    generated = tmp_path / "tvm_gen.c"
    P.write_gen_source(generated, module["manifests"], module["table"], bits)
    source = generated.read_text(encoding="utf-8")
    assert "const int tvm_witness[]" in source
    assert "const u64 tvm_input64_values[]" in source
    assert "u64 tvm_input64(int which)" in source
    assert (P.HEADER_VERSION, P.HEADER_I_FIELDS, P.NAPI) == (5, 10, 29)
    assert "tvm_input64" not in P.API_SYMBOLS


@pytest.mark.parametrize("base", ["fs_base", "gs_base", "fs_base#2", "gs_base#2"])
def test_segment_address_stays_a_load_from_an_explicit_input(base):
    text = body_listing().replace(
        "    guest_rax_1 = gs_base",
        f"    v1:64 = 0x184 + {base}\n"
        "    v2:8 = load8 [v1:64] @m1\n"
        "    guest_rax_1 = zext64(v2:8)",
    )
    function = G.parse_listing(text)
    ir, manifest = W.emit_whole(function, mem_mode="sealed")
    assert manifest["input64_names"] == [base]
    assert "call i64 @tvm_input64" in ir
    assert "call i8 @tvm_ld8(ptr %state, i64 %" in ir
    assert "call i8 @tvm_ld8(ptr %state, i64 388)" not in ir
    binding.parse_assembly(ir).verify()


def test_epochs_are_separate_inputs_and_box_flag_semantics_stay_unchanged():
    function = G.parse_listing(body_listing("gs_base + gs_base#1"))
    text, manifest = W.emit_whole(function)
    assert manifest["undef_table"] == ["gs_base", "gs_base#1"]
    assert "call i64 @tvm_input64(i32 0)" in text
    assert "call i64 @tvm_input64(i32 1)" in text
    context = I.Ctx()
    result = I.run_block(function.blocks[0], context, I.Mem(),
                         I.Inputs(undef={"gs_base": 1 << 40, "gs_base#1": 7}))
    assert result.errors == []
    assert context.read(0, 64) == (1 << 40) + 7
    assert G.parse_expr("box1#rax") == ("witness", "box1#rax")
    assert G.parse_expr("div_undefined_cf#1") == ("undef", "div_undefined_cf#1")


@pytest.fixture
def runtime_library(tmp_path, monkeypatch):
    import toolchain

    monkeypatch.setattr(diff, "BUILD", tmp_path)
    dll = tmp_path / "input64_runtime.dll"
    toolchain.link_dll([str(diff.runtime_object())], str(dll),
                       extra_args=("/EXPORT:tvm_undef_flag",))
    library = ctypes.CDLL(str(dll))
    yield library
    import _ctypes
    _ctypes.FreeLibrary(library._handle)


def test_runtime_full_width_input_table_is_independent_bounded_and_cleared(runtime_library):
    library = runtime_library
    setter = library.tvm_set_input64
    setter.argtypes = [ctypes.c_int, ctypes.c_uint64]
    getter = library.tvm_input64
    getter.argtypes = [ctypes.c_int]
    getter.restype = ctypes.c_uint64
    library.tvm_set_undef.argtypes = [ctypes.c_int, ctypes.c_int]
    library.tvm_undef_flag.argtypes = [ctypes.c_int]
    library.tvm_undef_flag.restype = ctypes.c_int
    for index, value in [(0, 0xFEDCBA9876543210), (8191, (1 << 64) - 1)]:
        setter(index, value)
        library.tvm_set_undef(index, 3)
        assert getter(index) == value
        assert library.tvm_undef_flag(index) == 1
    for index in (-1, 8192):
        setter(index, 123)
        assert getter(index) == 0
    library.tvm_clear_undef()
    assert getter(0) == getter(8191) == 0
    assert library.tvm_undef_flag(0) == 0


@pytest.mark.parametrize("opt", [0, 2])
@pytest.mark.parametrize("shape", ["body", "bare-branch", "load"])
def test_compiled_input64_matches_interpreter_with_high_bits(tmp_path, monkeypatch, opt, shape):
    monkeypatch.setattr(diff, "BUILD", tmp_path)
    memory = ctypes.create_string_buffer(16)
    address = ctypes.addressof(memory)
    assert address > 1 << 32
    ctypes.c_uint64.from_address(address + 8).value = 0xA123456789ABCDEF
    value = 0xFEDCBA9800000000
    listing = body_listing("ctrl_dr7")
    name = "ctrl_dr7"
    if shape == "bare-branch":
        listing = branch_listing()
        name = "gs_base#1"
        value = 1 << 32
    elif shape == "load":
        listing = body_listing().replace(
            "    guest_rax_1 = gs_base",
            "    v1:64 = 0x8 + gs_base\n"
            "    v2:64 = load64 [v1:64] @m1\n"
            "    guest_rax_1 = v2:64",
        )
        name, value = "gs_base", address
    function = G.parse_listing(listing)
    text, manifest = W.emit_whole(function)
    dll = diff.build_module(text, f"input64_{shape}", opt=opt)
    library = ctypes.CDLL(str(dll))
    try:
        setter = library.tvm_set_input64
        setter.argtypes = [ctypes.c_int, ctypes.c_uint64]
        setter(manifest["undef_table"].index(name), value)
        call = getattr(library, manifest["function"])
        call.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        call.restype = ctypes.c_int64
        context = I.Ctx()
        mem = I.Mem(regions=[(address, address + 16)])
        mem.store(address + 8, 64, 0xA123456789ABCDEF)
        result = I.run_function(function, context, mem, I.Inputs(undef={name: value}))
        assert result.finished and not result.errors
        native_context = ctypes.create_string_buffer(I.CTX_BYTES)
        assert call(native_context, 100) == result.steps
        assert bytes(native_context) == bytes(context.mem)
    finally:
        import _ctypes
        _ctypes.FreeLibrary(library._handle)


def test_whole_harness_reports_binary_sampling_instead_of_64_bit_exhaustion():
    cases, mode = diff_whole._cases(["flag_af", "gs_base"])
    assert len(cases) == 4
    assert "binary sampling" in mode
    assert "exhaustive over" not in mode
    assert diff_whole._cases(["flag_af"])[1] == "exhaustive over 2^1"


@pytest.mark.parametrize("harness", ["block", "whole"])
def test_differential_harness_routes_input64_separately_and_reports_sampling(tmp_path, monkeypatch, harness):
    monkeypatch.setattr(diff, "BUILD", tmp_path)
    function = G.parse_listing(body_listing("ctrl_cr8 + zext64(flag_af)"))
    if harness == "block":
        result = diff.compare_block(function, function.blocks[0], tmp_path / "unused.dll")
    else:
        result = diff_whole.compare_function(function, fuel=10)
    assert result["ok"], result
    assert "binary sampling" in result["cases_mode"]
    assert "exhaustive over" not in result["cases_mode"]


def test_whole_differential_harness_routes_a_high_input_value(tmp_path, monkeypatch):
    monkeypatch.setattr(diff, "BUILD", tmp_path)
    monkeypatch.setattr(diff_whole, "_cases", lambda table: (
        [{"ctrl_cr8": 0xFEDCBA9876543210, "flag_af": 1}], "explicit high input64 case"))
    function = G.parse_listing(body_listing("ctrl_cr8 + zext64(flag_af)"))
    result = diff_whole.compare_function(function, fuel=10)
    assert result["ok"], result


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("chunked", [False, True])
def test_payload_really_links_input64_without_changing_header(tmp_path, monkeypatch, bits, chunked):
    listing = tmp_path / "input.txt"
    listing.write_text(body_listing("ctrl_cr8 + gs_base#1", bits=bits), encoding="utf-8")
    if chunked:
        monkeypatch.setattr(P, "MAX_WHOLE_STATEMENTS", -1)
    result = P.build([listing], tmp_path / "payload", split=1 if chunked else 0)
    assert result["nfunc"] == 1
    assert result["native_bits"] == bits
    assert result["input64_names"] == ["ctrl_cr8", "gs_base#1"]
    assert result["inputs_assigned"] == {"ctrl_cr8": P.WITNESS_VALUE, "gs_base#1": P.WITNESS_VALUE}
    header = P.read_header((tmp_path / "payload" / "payload.bin").read_bytes())
    assert header["version"] == 5
    assert set(header["api"]) == set(P.API_SYMBOLS)

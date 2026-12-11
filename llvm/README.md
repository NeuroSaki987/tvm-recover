# Explicit 64-bit model inputs

The LLVM backend accepts these exact, case-sensitive names:

| Listing name | Meaning in the model |
| --- | --- |
| `ctrl_crN`, `ctrl_drN` | An assigned control/debug-register input; `N` is one or more ASCII decimal digits |
| `fs_base`, `gs_base` | An assigned segment-base input |
| `fs_base#N`, `gs_base#N` | A distinct assigned input for a named epoch |

These names become the value IR operation `('input64', name)`. Their width is
always 64 bits, including in PE32 listings. A `:64` suffix is accepted; a
conflicting width is refused. Similar names such as `ctrl_cr8junk`,
`ctrl_cr8#1`, or `gs_base#1junk` remain unsupported. An epoch suffix only
distinguishes input identities; this backend change adds no engine `swapgs`
behavior.

An explicit input is a value supplied to the model. It does **not** read the
CPU's CR/DR registers, FS/GS base, KPCR, or real kernel state. A segment-relative
load remains a load whose address depends on that input; it is not a recovered
constant.

## Interpreter and compiled runtime

The interpreter accepts full-width assignments in the existing name dictionary:

```python
inputs = interp.Inputs(undef={"gs_base": 0x1234567800000000})
```

Both statement operands and bare branch conditions read that assignment through
`Inputs.witness()`, modulo 2^64. A missing assignment is an error.

The module's existing sorted witness-name table supplies the index for
`i64 @tvm_input64(i32 index)`. Its runtime storage is separate from the legacy
flag/box channel:

- `tvm_set_input64(int index, unsigned long long value)` preserves all 64 bits.
- `tvm_input64(int index)` returns the assigned value, or zero for an invalid index.
- `tvm_clear_undef()` clears both input and legacy flag tables.
- Existing `tvm_set_undef`, `tvm_undef_flag`, and boxed-value semantics are unchanged.

The block and whole-function differential harnesses choose the setter by the exact
input name. They retain their existing 0/1 assignments and label runs containing
`input64` as **binary sampling**, never as exhaustive coverage of a 64-bit domain.
The synthetic tests separately compile and execute high-bit values and loads
through real addresses above 2^32.

## Payload assignment and compatibility

Generated payload C keeps the existing `const int tvm_witness[]` and adds a
separate read-only `const u64 tvm_input64_values[]`, indexed by the same module
name table, plus the `tvm_input64` getter. Both tables use the existing
`WITNESS_VALUE` build-time assignment, which defaults to **zero**. A payload
therefore executes an explicitly assigned model; its zero base is not evidence
about the machine on which the original code ran.

JSON manifests list `input64_names`; the build manifest also records
`inputs_assigned`. These are descriptive JSON fields. `API_SYMBOLS`, the binary
header's field count and version (5), and native pointer-size/PE32 layouts are
unchanged. The new getter is linked internally rather than added to the header
API.

## Verification

From the repository root:

```text
python -B -m pytest llvm/tests/test_input64.py -q
python -B -m pytest llvm/tests -q
```

Parsing, width, branch, shared-table, and LLVM verifier cases use synthetic
listings. Native execution and real AMD64/PE32 payload builds require Windows,
llvmlite, MSVC, and the appropriate x86/x64 compiler and assembler tools.
No private corpus or reference executable is required.

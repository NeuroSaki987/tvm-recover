# AMD64 SEH metadata

This optional package reads `IMAGE_DIRECTORY_ENTRY_EXCEPTION` (directory 3).
It does not rely on a section being named `.pdata`. It parses runtime function
ranges, padded `UNWIND_INFO`, chained functions, and candidate C scope records.
It has no additional dependencies.

The engine reaches it through `engine/core/sehl.py`. Validated scope boundaries
add forward-decode seeds to entry analysis. They do not add CFG edges or promote
metadata destinations to recovered VM roots. `root_candidates()` reports raw
proposals separately.

Automatic scope anchors require an executable handler thunk resolving to the
`__C_specific_handler` import, complete scope data, executable addresses,
and each entire try region within one runtime-function range and one executable
section. Indirect thunk operands must identify a recognized import slot; slot
contents are never decoded as handler code. The handler
constants 0, 1 and 0xffffffff remain constants. An unknown language-specific
handler's data can be inspected as candidate records, but does not seed decoding.
Statically linked handlers and other language-specific formats are intentionally
not inferred from a plausible byte layout.

`TVM_SEH=0` (also `off`, `no`, `false`) disables the integration. A missing optional
package, malformed metadata, PE32, and non-AMD64 images preserve baseline recovery.
Parsing errors are exposed through `UnwindTable.problems`; incomplete scopes do
not become anchors, and unresolved/cyclic chains have no claimed primary.

Run the synthetic regression suite from `engine/`:

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_seh_metadata.py
```

The structure layout follows Microsoft's x64 exception-handling documentation:
https://learn.microsoft.com/en-us/cpp/build/exception-handling-x64

These tests establish parsing and integration behavior. No recovery-rate claims
from the donor workspace's private sample corpus are carried into this package.

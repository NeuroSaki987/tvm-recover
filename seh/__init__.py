"""Optional pure Python AMD64 SEH metadata support."""

from .analysis import code_anchors, root_candidates, scope_classify, summary
from .unwind import parse_unwind_table


def available():
    return True

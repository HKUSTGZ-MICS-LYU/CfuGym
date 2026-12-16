"""CFU submission declarations, independent of model tools and workflow.

An empty error means a consistent declaration, not a validated design.
"""

from typing import Any


def implementation_submit_error(args: dict[str, Any], *, submit_tool_name: str = "submit_stage") -> str:
    """Validate the model declaration independently of provider-side schemas."""
    unknown = set(args) - {"delivery", "design_type", "unimplemented", "unverified"}
    if unknown:
        return f"{submit_tool_name} contains unknown fields: " + ", ".join(sorted(map(str, unknown)))
    design_type = args.get("design_type")
    if not isinstance(design_type, str) or design_type not in ("complete", "draft"):
        return "design_type must be explicitly 'complete' or 'draft'"
    for key in ("unimplemented", "unverified"):
        items = args.get(key, [])
        if not isinstance(items, list) or any(not isinstance(item, str) or not item.strip() for item in items):
            return f"{key} must be a list of nonempty strings"
    if design_type == "draft" and not args.get("unimplemented"):
        return "draft requires a nonempty unimplemented list naming missing behavior"
    if design_type == "complete" and args.get("unimplemented"):
        return "complete cannot declare unimplemented behavior; use draft"
    return ""

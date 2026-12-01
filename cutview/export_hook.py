"""LATER HOOK - tractor export. NOT BUILT. INTENTIONALLY EMPTY.

Cutview v1 does NOT write FieldLevel.xml or any WM-Drain / Trimble file, and does not guess its contents.
When Randy has a real WM-Drain sample file and the go-ahead, the exporter goes here.
Until then the Menu shows a greyed-out "Export to tractor (later)" item that does nothing.
"""

EXPORT_AVAILABLE = False


def export_to_tractor(*_args, **_kwargs):
    raise NotImplementedError("Tractor export is not built in Cutview yet.")

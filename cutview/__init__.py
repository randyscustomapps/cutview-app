"""Cutview drainage viewer (preview).

Keep this file tiny and free of imports: the Windows / Linux launcher imports it to read the version before it
decides whether to run the bundled code or a downloaded update."""
__version__ = "1.4.1"
# Bump __min_runtime__ only when an update needs Python libraries (or library versions) that an older Cutview.exe
# does not have. The launcher refuses an update whose __min_runtime__ is above its own RUNTIME: that needs a rebuild.
__min_runtime__ = 1

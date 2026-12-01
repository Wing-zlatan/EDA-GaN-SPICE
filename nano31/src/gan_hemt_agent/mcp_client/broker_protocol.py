"""Shared bounds and version for the local broker JSON-lines transport."""

PROTOCOL_VERSION = 3
# Includes the newline. Upload frames are ~1 MiB; downloads can be larger.
MAX_FRAME_BYTES = 64 * 1024 * 1024

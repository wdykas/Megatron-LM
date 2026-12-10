# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Process settings that inference launchers apply before torch is imported.

This module must only import the standard library, so launchers can call it
above their ``import torch``.
"""

import os


def keep_mimalloc_off_huge_pages() -> None:
    """Stop mimalloc from marking its memory for transparent huge pages.

    PyTorch's CPU allocator and pyarrow use mimalloc on some platforms, such as
    Linux on aarch64. By default it marks its arenas for huge pages. The kernel's
    khugepaged thread then collapses them and holds the process's memory-map lock
    while it copies, which stalls any engine thread that touches new memory. At
    large expert parallelism one stalled rank stalls every GPU.

    mimalloc reads this setting when it loads, so call this before importing torch
    or pyarrow. A value the user already set is kept.
    """
    os.environ.setdefault("MIMALLOC_ARENA_EAGER_COMMIT", "0")

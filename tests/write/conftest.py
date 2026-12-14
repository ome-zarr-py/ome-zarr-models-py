from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def credentialed_fs() -> dict[str, Any]:
    """Register `tokenmem://`, an in-memory store that needs credentials (like S3).

    Returns the `storage_options` that open it.
    """
    fsspec = pytest.importorskip("fsspec")
    from fsspec.implementations.memory import MemoryFileSystem

    class TokenMemoryFileSystem(MemoryFileSystem):
        protocol = "tokenmem"

        def __init__(self, *args: Any, token: str | None = None, **kwargs: Any):
            if token != "secret":
                raise PermissionError("tokenmem:// needs token='secret'")
            super().__init__(*args, **kwargs)

        @classmethod
        def _strip_protocol(cls, path: Any) -> Any:
            memory_path = str(path).replace("tokenmem://", "memory://", 1)
            return super()._strip_protocol(memory_path)

    fsspec.register_implementation("tokenmem", TokenMemoryFileSystem, clobber=True)
    return {"token": "secret"}

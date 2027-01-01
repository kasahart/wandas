"""Install a package that was uploaded a moment ago, once the package index lists it.

``run_pyodide_tests.mjs`` runs this file inside Pyodide.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable

RETRY_SECONDS = 15.0


async def install_when_listed(
    install: Callable[..., Awaitable[object]],
    requirement: str,
    *,
    constraints: list[str],
    wait_seconds: float,
) -> None:
    """Call ``install``, again while the index has no wheel for ``requirement``, for ``wait_seconds`` at most."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            await install(requirement, constraints=constraints)
            return
        except ValueError as error:
            # micropip: "Can't find a pure Python 3 wheel for 'wandas==1.2.3'."
            # It names a dependency here when that is what is missing; waiting does not help then.
            if f"wheel for '{requirement}'" not in str(error) or time.monotonic() >= deadline:
                raise
        print(f"The package index does not list {requirement} yet; trying again in {RETRY_SECONDS:g} s", flush=True)
        await asyncio.sleep(RETRY_SECONDS)

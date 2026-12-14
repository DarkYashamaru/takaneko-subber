from collections.abc import Callable


ProgressCallback = Callable[[str], None]


def no_progress(_message: str) -> None:
    pass

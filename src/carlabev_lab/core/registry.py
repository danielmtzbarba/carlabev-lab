from collections.abc import Callable


class Registry[T]:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        def add(item: T) -> T:
            if name in self._items:
                raise ValueError(f"Duplicate {self.kind} {name!r}")
            self._items[name] = item
            return item

        return add

    def get(self, name: str) -> T:
        try:
            return self._items[name]
        except KeyError:
            available = ", ".join(self.names()) or "none"
            raise KeyError(
                f"Unknown {self.kind} {name!r}. Available: {available}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._items)

import os
from pathlib import Path
from typing import Union
import warnings


class DatadirWriter:
    """Writer class to create kaldi like data directory.

    Examples:
        >>> with DatadirWriter("output") as writer:
        ...     # output/sub.txt is created here
        ...     subwriter = writer["sub.txt"]
        ...     # Write "uttidA some/where/a.wav"
        ...     subwriter["uttidA"] = "some/where/a.wav"
        ...     subwriter["uttidB"] = "some/where/b.wav"

    """

    def __init__(self, p: Union[Path, str]):
        """Initialize DatadirWriter.
        
            Args:
                p: TODO.
            """
        self.path = Path(p).absolute()
        self._written_files = set()
        self.chilidren = {}
        self.fd = None
        self.has_children = False
        self.keys = set()

    def for_directory(self, directory):
        """Reuse the current writer or close it and carry over the file history."""
        try:
            if self.path.samefile(directory):
                return self
        except FileNotFoundError:
            pass
        writer = DatadirWriter(directory)
        writer._written_files = self._written_files
        self.close()
        return writer

    def __enter__(self):
        """Internal: enter  ."""
        return self

    def __getitem__(self, key: str) -> "DatadirWriter":
        """Internal: getitem  .
        
            Args:
                key: Sample identifiers.
            """
        if self.fd is not None:
            raise RuntimeError("This writer points out a file")

        if key not in self.chilidren:
            w = DatadirWriter(self.path / key)
            w._written_files = self._written_files
            self.chilidren[key] = w
            self.has_children = True

        retval = self.chilidren[key]
        return retval

    def __setitem__(self, key: str, value: str):
        """Internal: setitem  .
        
            Args:
                key: Sample identifiers.
                value: TODO.
            """
        if self.has_children:
            raise RuntimeError("This writer points out a directory")
        if key in self.keys:
            warnings.warn(f"Duplicated: {key}")

        if self.fd is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fd = self.path.open("a", encoding="utf-8")
            stat = os.fstat(self.fd.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity not in self._written_files:
                self.fd.truncate(0)
                self._written_files.add(identity)

        self.keys.add(key)
        self.fd.write(f"{key} {value}\n")
        self.fd.flush()

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Internal: exit  .
        
            Args:
                exc_type: TODO.
                exc_val: TODO.
                exc_tb: TODO.
            """
        self.close()

    def close(self):
        """Close."""
        if self.has_children:
            prev_child = None
            for child in self.chilidren.values():
                child.close()
                if prev_child is not None and prev_child.keys != child.keys:
                    warnings.warn(
                        f"Ids are mismatching between " f"{prev_child.path} and {child.path}"
                    )
                prev_child = child

        elif self.fd is not None:
            self.fd.close()

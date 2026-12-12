"""Read contiguous ranges of physical rows from a Parquet file."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq


@dataclass
class ParquetRows:
    path: Path

    @cached_property
    def columns(self):
        return pq.read_schema(self.path).names

    @cached_property
    def offsets(self):
        metadata = pq.read_metadata(self.path)
        sizes = (metadata.row_group(i).num_rows for i in range(metadata.num_row_groups))
        return list(accumulate(sizes, initial=0))

    def locate(self, row):
        if not 0 <= row < self.offsets[-1]:
            raise ValueError(f"{self.path}: row {row} is outside the file")
        group = bisect_right(self.offsets, row) - 1
        return group, row - self.offsets[group]

    def read(self, start, stop, columns=None, *, exclude=()):
        first, offset = self.locate(start)
        last, _ = self.locate(stop - 1)
        with pq.ParquetFile(self.path) as file:
            if exclude:
                names = file.schema_arrow.names if columns is None else columns
                columns = [name for name in names if name not in exclude]
            table = file.read_row_groups(list(range(first, last + 1)), columns=columns)
        return pl.DataFrame(table.slice(offset, stop - start))

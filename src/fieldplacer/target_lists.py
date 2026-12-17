"""
Reads files that list targets, for --batch and --group.

There are three formats, and which one a file has is worked out from what is in it:

- A name or Gaia ID on each line, and optionally a weight. A weight after a name needs a comma before it, as
  names can have spaces and numbers in them.
- Columns separated by spaces or commas, with the Gaia DR2 ID in the third.
- A table with | between its columns, and a GAIA_ID column. Targets without an ID there are found by their name, from a
  column called NAME or OBJECT. The table can also have a WEIGHT column.
"""
import logging
import re
from pathlib import Path

from .names import read_gaia_id

logger = logging.getLogger(__name__)

NAME_COLUMNS = ('NAME', 'OBJECT')


def find_list(name):
    """Get the path of a target list, which can be in a target_lists folder in the current folder."""
    path = Path(name).expanduser()
    if not path.is_file() and (Path('target_lists') / name).is_file():
        return Path('target_lists') / name
    if not path.is_file():
        raise FileNotFoundError(f"Target list not found: {path}")
    return path


def read_rows(path):
    """
    Read a target list.

    Args:
        path: Path to the file

    Returns:
        List of (name or Gaia ID, weight) for each target, as text. The weight is None if it is not given.

    Raises:
        ValueError: If the file has no column of targets, or too many columns
    """
    lines = [(number, line.strip()) for number, line in enumerate(Path(path).read_text().splitlines(), 1)]
    lines = [(number, line) for number, line in lines if line and not line.startswith('#')]
    if any('|' in line for _, line in lines):
        return _read_table(path, lines)
    columns = [line.replace(',', ' ').split() for _, line in lines]
    in_third = [len(row) > 2 and bool(re.fullmatch(r'\d{9,}', row[2])) and row[0].casefold() != 'gaia' for row in columns]
    if any(in_third):
        for (number, line), found in list(zip(lines, in_third))[1:]:  # the first may have the names of the columns
            if not found:
                logger.warning(f"WARNING: line {number} of {path} was ignored, as its third column is not a Gaia DR2 ID")
        return [(row[2], None) for row, found in zip(columns, in_third) if found]
    return [_read_line(path, number, line) for number, line in lines]


def _read_line(path, number, line):
    """Read a name or ID, then optionally a weight."""
    if ',' in line:
        parts = [part.strip() for part in line.split(',')]
        if len(parts) > 2:
            raise ValueError(f"Line {number} of {path} has {len(parts)} columns, but none of them is called NAME or "
                             f"GAIA_ID. Use only a name and a weight, or a table with | between its columns")
        return parts[0], parts[1] or None
    words = line.split()
    if words[0].isdigit() and len(words) == 2:
        return tuple(words)
    return line, None


def _read_table(path, lines):
    """Read a table with | between its columns."""
    table = [(number, [cell.strip() for cell in line.strip('|').split('|')]) for number, line in lines
             if line.strip('|-+: \t')]
    header = table[0][1]
    wanted = [column for column in ('GAIA_ID', *NAME_COLUMNS) if column in header]
    if not wanted:
        raise ValueError(f"{path} has no column called GAIA_ID, NAME or OBJECT")

    def cell(row, column):
        place = header.index(column) if column in header else len(row)
        return row[place] if place < len(row) else ''

    rows = []
    for number, row in table[1:]:
        gaia_id = cell(row, 'GAIA_ID')
        # Anything else in this column means that the ID is missing, such as a dash
        target = gaia_id if read_gaia_id(gaia_id) else next(filter(None, (cell(row, column) for column in wanted
                                                                     if column != 'GAIA_ID')), '')
        if target:
            rows.append((target, cell(row, 'WEIGHT') or None))
        else:
            logger.warning(f"WARNING: line {number} of {path} was ignored, as it has no Gaia ID or name")
    return rows

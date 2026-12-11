"""Minimal .xlsx reader (standard library only; avoids adding openpyxl).

An .xlsx file is a zip of XML files: cell values live in
xl/worksheets/sheetN.xml, and text cells point into xl/sharedStrings.xml.
Returns the first sheet as a list of {column letter: text}.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_first_sheet(path: str | Path) -> list[dict[str, str]]:
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{_NS}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
    sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]
    rows = []
    for r in ET.fromstring(z.read(sheet)).iter(f"{_NS}row"):
        row = {}
        for c in r.findall(f"{_NS}c"):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            v, kind = c.find(f"{_NS}v"), c.get("t")
            if kind == "inlineStr":
                row[col] = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
            elif v is None:
                row[col] = ""
            elif kind == "s":
                row[col] = shared[int(v.text)]
            else:
                row[col] = v.text or ""
        rows.append(row)
    return rows

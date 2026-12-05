"""Minimal dependency-free .xlsx writer and reader (stdlib only), enough for the native-speaker scoring sheet.

Writer: several sheets, bold frozen header row, column widths, wrapped text, shaded input columns, drop-down lists and a
non-negative-integer validation. Reader: any xlsx saved by Excel / LibreOffice / Google Sheets (shared or inline strings).
"""
from __future__ import annotations

import re
import zipfile
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

_BAD_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _col(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _cell(ref: str, v: Any, style: int) -> str:
    if v is None or v == "":
        return f'<c r="{ref}" s="{style}"/>' if style else ""
    if isinstance(v, bool):
        v = "yes" if v else "no"
    if isinstance(v, (int, float)):
        return f'<c r="{ref}" s="{style}"><v>{v}</v></c>'
    t = escape(_BAD_XML.sub("", str(v)))
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{t}</t></is></c>'


STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFFFF2CC"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFD9D9D9"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="5">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="3" borderId="0" xfId="0" applyFont="1" applyFill="1"><alignment wrapText="1" vertical="top"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>
<xf numFmtId="0" fontId="0" fillId="2" borderId="0" xfId="0" applyFill="1" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top"/></xf>
</cellXfs></styleSheet>"""


def write_xlsx(path, sheets: list[dict[str, Any]]) -> None:
    """sheets: [{name, header: [str], rows: [[value]], widths: [int]?, lists: {col_idx: [options]}?, int_cols: [col_idx]?,
    input_cols: [col_idx]?, wrap_cols: [col_idx]?}]. Column indices are 0-based."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        ct = "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.'
                     f'spreadsheetml.worksheet+xml"/>' for i in range(len(sheets)))
        z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.'
                   'openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.'
                   'spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.'
                   'openxmlformats-officedocument.spreadsheetml.styles+xml"/>' + ct + "</Types>")
        z.writestr("_rels/.rels", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{REL_NS}">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                   'Target="xl/workbook.xml"/></Relationships>')
        sh = "".join(f'<sheet name="{escape(s["name"])}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, s in enumerate(sheets))
        z.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="{NS["m"]}" '
                   f'xmlns:r="{NS["r"]}"><sheets>{sh}</sheets></workbook>')
        rels = "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
                       f'worksheet" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(sheets)))
        rels += (f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
                 f'styles" Target="styles.xml"/>')
        z.writestr("xl/_rels/workbook.xml.rels", f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="{REL_NS}">{rels}</Relationships>')
        z.writestr("xl/styles.xml", STYLES)
        for i, s in enumerate(sheets):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", _sheet_xml(s))


def _sheet_xml(s: dict[str, Any]) -> str:
    header, rows = s["header"], s["rows"]
    inp, wrap = set(s.get("input_cols", [])), set(s.get("wrap_cols", []))
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', f'<worksheet xmlns="{NS["m"]}">',
           '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
           '</sheetView></sheetViews>', '<sheetFormatPr defaultRowHeight="15"/>']
    if s.get("widths"):
        out.append("<cols>" + "".join(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>' for i, w in enumerate(s["widths"])) + "</cols>")
    out.append("<sheetData>")
    out.append('<row r="1">' + "".join(_cell(f"{_col(j)}1", h, 1) for j, h in enumerate(header)) + "</row>")
    for i, r in enumerate(rows, start=2):
        cells = "".join(_cell(f"{_col(j)}{i}", v, 3 if j in inp else 2 if j in wrap else 4) for j, v in enumerate(r))
        out.append(f'<row r="{i}">{cells}</row>')
    out.append("</sheetData>")
    last = len(rows) + 1
    dvs = []
    for j, opts in sorted(s.get("lists", {}).items()):
        dvs.append(f'<dataValidation type="list" allowBlank="1" showErrorMessage="1" errorTitle="Pick from the list" '
                   f'error="Please choose one of: {escape(", ".join(opts))}" sqref="{_col(j)}2:{_col(j)}{max(last, 2)}">'
                   f'<formula1>"{escape(",".join(opts))}"</formula1></dataValidation>')
    for j in s.get("int_cols", []):
        dvs.append(f'<dataValidation type="whole" operator="greaterThanOrEqual" allowBlank="1" showErrorMessage="1" '
                   f'errorTitle="Whole number" error="Type a whole number, 0 or more." sqref="{_col(j)}2:{_col(j)}{max(last, 2)}">'
                   f'<formula1>0</formula1></dataValidation>')
    if dvs:
        out.append(f'<dataValidations count="{len(dvs)}">{"".join(dvs)}</dataValidations>')
    out.append("</worksheet>")
    return "".join(out)


# ------------------------------------------------------------------------------------------------ reader
def _text(el) -> str:
    return "".join(t.text or "" for t in el.iter(f"{{{NS['m']}}}t"))


def _col_index(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path) -> dict[str, list[list[str | None]]]:
    """Return {sheet name: rows} with every cell as str (numbers as their shortest form) or None when blank."""
    m = f"{{{NS['m']}}}"
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            shared = [_text(si) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(m + "si")]
        rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        out: dict[str, list[list[str | None]]] = {}
        for sh in ET.fromstring(z.read("xl/workbook.xml")).iter(m + "sheet"):
            tgt = rels[sh.get(f"{{{NS['r']}}}id")].lstrip("/")
            tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt
            rows: list[list[str | None]] = []
            for row in ET.fromstring(z.read(tgt)).iter(m + "row"):
                r_i = int(row.get("r")) - 1 if row.get("r") else len(rows)
                while len(rows) <= r_i:
                    rows.append([])
                cells: list[str | None] = []
                for c in row.iter(m + "c"):
                    j = _col_index(c.get("r")) if c.get("r") else len(cells)
                    while len(cells) <= j:
                        cells.append(None)
                    t, v = c.get("t"), c.find(m + "v")
                    if t == "inlineStr":
                        val = _text(c.find(m + "is"))
                    elif v is None or v.text is None:
                        val = None
                    elif t == "s":
                        val = shared[int(v.text)]
                    elif t in ("str", "e", None, "n", "b"):
                        val = v.text
                        if t in (None, "n"):
                            try:
                                f = float(val)
                                val = str(int(f)) if f == int(f) else repr(f)
                            except ValueError:
                                pass
                    else:
                        val = v.text
                    cells[j] = val if val != "" else None
                rows[r_i] = cells
            out[sh.get("name")] = rows
    return out

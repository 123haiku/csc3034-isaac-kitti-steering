"""Exports docs/assignment2_report.md to a formatted Word document (<10 pages) with embedded figures."""

from __future__ import annotations

import re
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent
REPORT_MD = REPO_ROOT / "docs" / "assignment2_report.md"
DOCX_OUT = REPO_ROOT / "docs" / "CSC3034_Assignment2_Report.docx"
OUTPUTS_DIR = REPO_ROOT / "assignment2_kitti_outputs"


def _set_cell_bg(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=55, bottom=55, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("CSC3034 Computational Intelligence — Assignment 2   |   Page ")
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    for fld_name in ("PAGE", "NUMPAGES"):
        if fld_name == "NUMPAGES":
            r_mid = p.add_run(" of ")
            r_mid.font.size = Pt(8.5)
            r_mid.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        fld_begin = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="{fld_name}"/>')
        p._p.append(fld_begin)


def _add_formatted_runs(p, text: str, base_size: float = 10.0):
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2])
            r.font.bold = True
            r.font.size = Pt(base_size)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(base_size - 0.8)
            r.font.color.rgb = RGBColor(0x0F, 0x4C, 0x81)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            r.font.italic = True
            r.font.size = Pt(base_size)
        else:
            r = p.add_run(tok)
            r.font.size = Pt(base_size)


def _commit_table(doc: docx.Document, rows: list[list[str]]):
    num_cols = len(rows[0])
    tbl = doc.add_table(rows=len(rows), cols=num_cols)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx]
        for c_idx, val in enumerate(row_vals[:num_cols]):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=40, bottom=40, left=75, right=75)
            if r_idx == 0:
                _set_cell_bg(cell, "0F172A")
            elif r_idx % 2 == 0:
                _set_cell_bg(cell, "F8FAFC")
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            clean_val = val.replace("**", "").replace("`", "")
            cr = cp.add_run(clean_val)
            cr.font.size = Pt(8.5)
            if r_idx == 0:
                cr.font.bold = True
                cr.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif "**" in val:
                cr.font.bold = True
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def _add_single_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(4)
    cr = cp.add_run(caption)
    cr.font.size = Pt(8.5)
    cr.font.italic = True
    cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def _add_side_by_side_isaac_views(doc: docx.Document, front_img: Path, over_img: Path, caption: str):
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c_idx, img_path in enumerate([front_img, over_img]):
        cell = tbl.rows[0].cells[c_idx]
        _set_cell_margins(cell, top=20, bottom=20, left=40, right=40)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_picture(str(img_path), width=Inches(3.25))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(2)
    cp.paragraph_format.space_after = Pt(4)
    cr = cp.add_run(caption)
    cr.font.size = Pt(8.5)
    cr.font.italic = True
    cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def create_report_docx():
    doc = docx.Document()

    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)
        _add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    # Header Title Block
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(4)
    title_r = title_p.add_run(
        "End-to-End Autonomous Vehicle Steering Angle Prediction Using a Convolutional Neural Network "
        "on the KITTI Benchmark in NVIDIA Isaac Sim with Hybrid Neuro-Fuzzy Supervision"
    )
    title_r.font.size = Pt(14.5)
    title_r.font.bold = True
    title_r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(6)
    sub_r = sub_p.add_run(
        "CSC3034 Computational Intelligence — Assignment 2 (2026 September Semester) | Sunway University"
    )
    sub_r.font.size = Pt(10)
    sub_r.font.bold = True
    sub_r.font.color.rgb = RGBColor(0x03, 0x69, 0xA1)

    authors = [
        ("Yeoh Choon Hern", "23100795"),
        ("Pang Wei Sheng", "24035115"),
        ("Roshan A/L Sivakumar", "23028285"),
        ("Dinesswar A/L Sathasivam", "23096910"),
    ]
    auth_tbl = doc.add_table(rows=1, cols=4)
    auth_tbl.style = "Table Grid"
    auth_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, (name, sid) in enumerate(authors):
        cell = auth_tbl.rows[0].cells[idx]
        _set_cell_bg(cell, "F1F5F9")
        _set_cell_margins(cell, top=40, bottom=40, left=50, right=50)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r1 = p.add_run(f"{name}\n")
        r1.font.bold = True
        r1.font.size = Pt(8.5)
        r2 = p.add_run(f"ID: {sid}")
        r2.font.size = Pt(8.0)
        r2.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    lines = REPORT_MD.read_text(encoding="utf-8").splitlines()
    repo_url = ""
    for ln in lines[:15]:
        s = ln.strip()
        if s.startswith("**Repository**:"):
            repo_url = s.split(":", 1)[1].strip()
            break
    if repo_url:
        repo_p = doc.add_paragraph()
        repo_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        repo_p.paragraph_format.space_before = Pt(2)
        repo_p.paragraph_format.space_after = Pt(4)
        rr1 = repo_p.add_run("Repository: ")
        rr1.font.size = Pt(8.5)
        rr1.font.bold = True
        rr1.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        rr2 = repo_p.add_run(repo_url)
        rr2.font.size = Pt(8.5)
        rr2.font.name = "Consolas"
        rr2.font.color.rgb = RGBColor(0x03, 0x69, 0xA1)
    else:
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(4)
    table_rows: list[list[str]] = []
    in_table = False

    figure_widths = {
        "dataset_eda.png": 5.8,
        "training_curves.png": 5.8,
        "benchmark_comparison.png": 5.8,
        "steering_predictions.png": 6.0,
        "isaac_sim_telemetry.png": 5.9,
        "hybrid_neuro_fuzzy_system.png": 5.4,
    }

    for line in lines:
        stripped = line.strip()

        # Skip markdown title metadata already placed in cover header
        if (
            stripped.startswith("# ")
            or stripped.startswith("**Course**:")
            or stripped.startswith("**Institution**:")
            or stripped.startswith("**Group Members**:")
            or stripped.startswith("**Repository**:")
            or stripped == "---"
        ):
            continue

        # Flush table if we exited table block
        if in_table and not (stripped.startswith("|") and stripped.endswith("|")):
            _commit_table(doc, table_rows)
            table_rows = []
            in_table = False

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            if all(set(c).issubset({"-", ":", " "}) for c in cells):
                continue
            table_rows.append(cells)
            in_table = True
            continue

        if stripped.startswith("## "):
            h = doc.add_paragraph()
            h.paragraph_format.space_before = Pt(8)
            h.paragraph_format.space_after = Pt(2)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(stripped[3:].strip())
            r.font.size = Pt(11.5)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            continue

        if stripped.startswith("### "):
            h = doc.add_paragraph()
            h.paragraph_format.space_before = Pt(5)
            h.paragraph_format.space_after = Pt(2)
            h.paragraph_format.keep_with_next = True
            r = h.add_run(stripped[4:].strip())
            r.font.size = Pt(10.5)
            r.font.bold = True
            r.font.color.rgb = RGBColor(0x03, 0x69, 0xA1)
            continue

        img_match = re.match(r"^!\[([^\]]+)\]\(([^)]+)\)$", stripped)
        if img_match:
            caption, rel_path = img_match.group(1), img_match.group(2)
            img_name = Path(rel_path).name
            img_path = OUTPUTS_DIR / img_name
            if img_name == "isaac_sim_overview.png":
                front_path = OUTPUTS_DIR / "isaac_sim_front_camera.png"
                if front_path.exists() and img_path.exists():
                    _add_side_by_side_isaac_views(doc, front_path, img_path, caption)
            elif img_path.exists():
                _add_single_figure(doc, img_path, caption, figure_widths.get(img_name, 5.6))
            continue

        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.12
            _add_formatted_runs(p, stripped[2:].strip(), base_size=10.2)
            continue

        if re.match(r"^\d+\.\s", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.12
            _add_formatted_runs(p, stripped, base_size=10.2)
            continue

        if stripped:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4.0)
            p.paragraph_format.line_spacing = 1.14
            _add_formatted_runs(p, stripped, base_size=10.5)

    if in_table and table_rows:
        _commit_table(doc, table_rows)

    doc.save(str(DOCX_OUT))
    print(f"[OK] Saved Word report to {DOCX_OUT} ({DOCX_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    create_report_docx()

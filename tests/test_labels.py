import pytest

from brkraw_tmpl import TemplateError, read_labels
from brkraw_tmpl.labels import format_tsv

ITKSNAP = """################################################
# ITK-SnAP Label Description File
    0     0    0    0        0  0  0    "Clear Label"
    1   255    0    0        1  1  1    "Cortex left"
    2     0  255    0        1  1  1    "Cortex right"
"""
FREESURFER = """#No. Label Name: R G B A
1  Cortex_L  255 0 0 0
2  Cortex_R  0 255 0 0
"""
TSV = "index\tname\tcolor\themisphere\n1\tCortex left\t#ff0000\tL\n2\tCortex right\t#00ff00\tR\n"
CSV = 'id,name,r,g,b\n1,"Cortex left",255,0,0\n2,Cortex right,0,255,0\n'
JSON = '{"1": "Cortex (L)", "2": "Cortex (R)"}'


@pytest.mark.parametrize("text", [ITKSNAP, FREESURFER, TSV, CSV, JSON])
def test_every_kind_is_recognized_from_content(tmp_path, text):
    path = tmp_path / "table.unknown"
    path.write_text(text, encoding="utf-8")
    labels = read_labels(path)
    assert [label.number for label in labels] == [1, 2]
    assert [label.hemisphere for label in labels] == ["L", "R"]
    assert all(label.color.startswith("#") and len(label.color) == 7 for label in labels)
    if text != JSON:
        assert [label.color for label in labels] == ["#ff0000", "#00ff00"]


def test_sides_only_when_all_names_have_one(tmp_path):
    path = tmp_path / "t.json"
    path.write_text('{"1": "Cortex_L", "2": "Ventricle"}', encoding="utf-8")
    assert [label.hemisphere for label in read_labels(path)] == [None, None]


def test_written_table_reads_back(tmp_path):
    path = tmp_path / "a.tsv"
    path.write_text("index\tname\tabbreviation\n3\tPons\tP\n4\tMedulla\tn/a\n", encoding="utf-8")
    labels = read_labels(path)
    path.write_text(format_tsv(labels), encoding="utf-8")
    assert read_labels(path) == labels


@pytest.mark.parametrize(
    "text, line",
    [
        (ITKSNAP + "broken line\n", "line 6"),
        (FREESURFER + "3 x\n", "line 4"),
        (TSV + "x\ty\t#000000\tL\n", "line 4"),
        (CSV + "3,too,few\n", "line 4"),
        ('{\n"1": "a",\n"b": "c"\n}', "line 3"),
        ("\nnothing we know\n", "line 2"),
    ],
)
def test_unreadable_line_is_named(tmp_path, text, line):
    path = tmp_path / "t"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(TemplateError, match=line):
        read_labels(path)

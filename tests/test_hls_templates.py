"""Interface-based HLS template selection and recursive include packaging."""

from pathlib import Path

import pytest

from genio.composer import ComposerError
from genio.core import Individual, StageChoice
from genio_use_cases.image_pipeline.hls import HLSImagePipelineComposer


ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = ROOT / "search_space/stages/definitions"
INSECT_TEMPLATES = ROOT / "use_cases/fpga_insect_segmentation/hls_templates/vitis_vision_image_pipeline"
XHEEP_TEMPLATES = ROOT / "use_cases/xheep_system_search/hls_templates/vitis_vision_image_pipeline"


@pytest.fixture
def custom_templates(tmp_path):
    (tmp_path / "future_bus_top.cpp.tpl").write_text(
        "// Future interface\n@INCLUDES@\nvoid @TOP_FUNCTION@() {\n"
        "@INTERMEDIATE_DECLARATIONS@\n@PIPELINE_BODY@\n}\n"
    )
    (tmp_path / "hls_config.cfg").write_text("[hls]\nsyn.top=top\nsyn.file=src/pipeline.cpp\n")
    return tmp_path


def make_package(templates, interface, **kwargs):
    composer = HLSImagePipelineComposer(
        DEFINITIONS, templates_path=templates, interface=interface,
        rows=8, cols=8, image_type="XF_8UC1", **kwargs,
    )
    return composer.compose(Individual("template", "test", {"pipeline": (StageChoice(0, "nop"),)}))


def test_new_interface_is_selected_by_filename(custom_templates):
    package = make_package(custom_templates, "future_bus")
    source = package.files["src/pipeline.cpp"]
    assert "// Future interface" in source
    assert "void top()" in source
    assert "@" not in source
    assert package.metadata["interface"] == "future_bus"


def test_all_include_files_are_packaged_recursively(custom_templates, tmp_path):
    includes = {
        "include/unused.hpp": "// Not referenced by the top\n",
        "include/detail/kernel.h": "// Nested include\n",
        "include/constants.inc": "static const int size = 5;\n",
    }
    for relative_path, content in includes.items():
        path = custom_templates / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (custom_templates / "include/empty").mkdir()
    package = make_package(custom_templates, "future_bus")
    assert {name: content for name, content in package.files.items() if name.startswith("include/")} == includes
    package_dir = package.materialize(tmp_path / "package")
    for relative_path, content in includes.items():
        assert (package_dir / relative_path).read_text() == content


def test_template_without_include_directory(custom_templates):
    package = make_package(custom_templates, "future_bus")
    assert set(package.files) == {"src/pipeline.cpp", "hls_config.cfg"}


def test_missing_template_reports_its_path(custom_templates):
    with pytest.raises(ComposerError, match="HLS top template not found") as error:
        make_package(custom_templates, "missing_bus")
    assert str(custom_templates / "missing_bus_top.cpp.tpl") in str(error.value)


@pytest.mark.parametrize("interface", ("", " ", "../future_bus", "/future_bus", "nested/future_bus", "nested\\future_bus"))
def test_interface_cannot_select_paths(custom_templates, interface):
    with pytest.raises(ComposerError, match="without path separators"):
        make_package(custom_templates, interface)


@pytest.mark.parametrize("templates,interface", (
    (INSECT_TEMPLATES, "fifo"),
    (INSECT_TEMPLATES, "axi_stream"),
    (INSECT_TEMPLATES, "axi_video"),
    (XHEEP_TEMPLATES, "safa_fifo"),
))
def test_existing_templates_package_all_local_includes(templates, interface):
    package = make_package(templates, interface)
    for path in (templates / "include").rglob("*"):
        if path.is_file():
            assert package.files[path.relative_to(templates).as_posix()] == path.read_text()
    assert "@" not in package.files["src/pipeline.cpp"]


def test_axi_video_uses_vitis_converters():
    source = make_package(INSECT_TEMPLATES, "axi_video").files["src/pipeline.cpp"]
    assert "xf::cv::AXIvideo2xfMat<" in source
    assert "xf::cv::xfMat2AXIvideo<" in source
    assert "axiStream2xfMat<" not in source


def test_safa_width_validation_is_preserved():
    with pytest.raises(ComposerError, match="stream widths of at most 32 bits"):
        make_package(XHEEP_TEMPLATES, "safa_fifo", npc="XF_NPPC8")

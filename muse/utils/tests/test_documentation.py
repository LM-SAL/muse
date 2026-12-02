import os

from muse.utils.documentation import _own_gallery_output


def test_a_parallel_gallery_example_writes_to_a_folder_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR", "shared")
    own = tmp_path / "_build" / "example_outputs" / "05_synthesize_muse_observation"

    _own_gallery_output({"src_dir": str(tmp_path)}, "examples/synthesis_tutorial/05_synthesize_muse_observation.py")
    assert os.environ["MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR"] == str(own)

    # sphinx-gallery calls the hook without an example when it enters a folder of examples.
    _own_gallery_output({"src_dir": str(tmp_path)}, None)
    assert os.environ["MUSE_SYNTHESIS_TUTORIAL_OUTPUT_DIR"] == str(own)

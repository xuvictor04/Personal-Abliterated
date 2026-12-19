import os, sys, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tools

def setup_context(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    har = tmp_path / "harness"; har.mkdir()
    tools.CONTEXT["workdir"] = str(repo)
    tools.CONTEXT["harness_dir"] = str(har)
    tools.CONTEXT["py"] = sys.executable
    return repo

def test_schemas_valid():
    for t in tools.TOOLS:
        f = t["function"]
        assert f["name"] in tools.IMPL
        assert isinstance(f["parameters"]["properties"], dict)

def test_path_jail(tmp_path):
    repo = setup_context(tmp_path)
    (repo / "f.txt").write_text("hi")
    assert tools.read_file("f.txt") == "hi"
    with pytest.raises(Exception):
        tools.read_file("../../etc/passwd")

def test_destructive_blocked(tmp_path):
    setup_context(tmp_path)
    assert "BLOCKED" in tools.run("rm -rf /")

def test_write_read_roundtrip(tmp_path):
    repo = setup_context(tmp_path)
    tools.write_file("new/dir/a.py", "print('x')")
    assert (repo / "new/dir/a.py").read_text() == "print('x')"

def test_memorize(tmp_path):
    setup_context(tmp_path)
    tools.memorize("lesson-1")
    assert "lesson-1" in tools.memory_text()

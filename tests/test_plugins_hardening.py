"""Hardening tests: malformed plugins and scaffold overwrite hazards."""

import os
import sys
import warnings
from unittest.mock import MagicMock, patch

import pytest

from model_clinic._plugins import (
    list_plugins,
    load_plugins,
    plugins_loaded,
    reset_plugins_loaded,
)
from model_clinic._tools import new_plugin, plugins_cmd
from model_clinic.clinic import ConditionRegistry


@pytest.fixture(autouse=True)
def _reset_flag():
    reset_plugins_loaded()
    yield
    reset_plugins_loaded()


def make_ep(name="p", load_return=None, load_side_effect=None, value="pkg.mod:register", dist=None):
    ep = MagicMock()
    ep.name = name
    ep.value = value
    ep.dist = dist
    if load_side_effect is not None:
        ep.load.side_effect = load_side_effect
    else:
        ep.load.return_value = load_return
    return ep


def detector(name, tensor, ctx):
    return []


# Patch via the module path used in existing tests for consistency.
def eps_patch(eps):
    return patch("model_clinic._plugins.importlib.metadata.entry_points", return_value=eps)


class TestDiscoveryFailures:
    def test_entry_points_raising_load(self):
        registry = ConditionRegistry()
        with patch(
            "model_clinic._plugins.importlib.metadata.entry_points",
            side_effect=RuntimeError("corrupt dist-info"),
        ):
            with pytest.warns(UserWarning, match="Failed to discover"):
                loaded = load_plugins(registry)
        assert loaded == []
        # Flag set: diagnose() must not retry (and re-warn) on every call.
        assert plugins_loaded()

    def test_entry_points_raising_list(self):
        with patch(
            "model_clinic._plugins.importlib.metadata.entry_points",
            side_effect=ValueError("bad entry_points.txt"),
        ):
            with pytest.warns(UserWarning, match="Failed to discover"):
                assert list_plugins() == []

    def test_entry_points_returning_none(self):
        with patch("model_clinic._plugins.importlib.metadata.entry_points", return_value=None):
            with pytest.warns(UserWarning, match="Failed to discover"):
                assert load_plugins(ConditionRegistry()) == []


class TestMalformedEntryPoints:
    def test_name_property_raising_does_not_block_other_plugins(self):
        class BadNameEP:
            value = "m:f"
            dist = None

            @property
            def name(self):
                raise RuntimeError("name boom")

            def load(self):
                raise RuntimeError("load boom")

        registry = ConditionRegistry()
        good = make_ep("good", lambda r: r.register("good_check", detector))
        with eps_patch([BadNameEP(), good]):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                loaded = load_plugins(registry)
        assert loaded == ["good"]
        assert "good_check" in registry._detectors
        assert any("<unnamed>" in str(x.message) for x in w)

    def test_non_callable_register(self):
        with eps_patch([make_ep("nc", load_return=42)]):
            with pytest.warns(UserWarning, match="not callable"):
                assert load_plugins(ConditionRegistry()) == []

    def test_none_name_loads_as_unnamed(self):
        registry = ConditionRegistry()
        ep = make_ep(None, lambda r: r.register("x_check", detector))
        with eps_patch([ep]):
            assert load_plugins(registry) == ["<unnamed>"]


class TestPartialRegistrationRollback:
    def test_failed_plugin_leaves_no_partial_detectors(self):
        registry = ConditionRegistry()
        original = lambda n, t, c: []  # noqa: E731
        registry.register("existing", original, risk="low")

        def bad(reg):
            reg.register("partial_check", detector)
            reg.register("existing", lambda n, t, c: [1])
            raise RuntimeError("halfway")

        with eps_patch([make_ep("bad", bad)]):
            with pytest.warns(UserWarning, match="bad"):
                loaded = load_plugins(registry)
        assert loaded == []
        assert "partial_check" not in registry._detectors
        assert registry._detectors["existing"] is original

    def test_successful_plugin_registrations_kept(self):
        registry = ConditionRegistry()

        def good(reg):
            reg.register("kept_check", detector)

        with eps_patch([make_ep("good", good)]):
            assert load_plugins(registry) == ["good"]
        assert "kept_check" in registry._detectors


class TestDuplicateNames:
    def test_duplicate_successful_plugin_not_registered_twice(self):
        registry = ConditionRegistry()
        calls = []

        def reg(r):
            calls.append(1)
            r.register("dup_check", detector)

        with eps_patch([make_ep("dup", reg), make_ep("dup", reg)]):
            with pytest.warns(UserWarning, match="duplicate"):
                loaded = load_plugins(registry)
        assert loaded == ["dup"]
        assert len(calls) == 1

    def test_duplicate_after_failure_still_attempted(self):
        registry = ConditionRegistry()

        def bad(r):
            raise RuntimeError("nope")

        def good(r):
            r.register("fallback_check", detector)

        with eps_patch([make_ep("same", bad), make_ep("same", good)]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                loaded = load_plugins(registry)
        assert loaded == ["same"]
        assert "fallback_check" in registry._detectors


class TestSystemExitPlugin:
    def test_register_calling_sys_exit_is_skipped(self):
        registry = ConditionRegistry()

        def exiter(r):
            raise SystemExit(3)

        good = make_ep("good", lambda r: r.register("after_exit", detector))
        with eps_patch([make_ep("exiter", exiter), good]):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                loaded = load_plugins(registry)
        assert loaded == ["good"]
        assert "after_exit" in registry._detectors
        assert any("exiter" in str(x.message) for x in w)
        assert plugins_loaded()

    def test_load_calling_sys_exit_is_skipped(self):
        ep = make_ep("loadexiter", load_side_effect=SystemExit(1))
        with eps_patch([ep]):
            with pytest.warns(UserWarning, match="loadexiter"):
                assert load_plugins(ConditionRegistry()) == []


class TestListPluginsMalformed:
    def test_none_attributes(self):
        ep = make_ep(None, value=None, dist=None)
        with eps_patch([ep]):
            result = list_plugins()
        assert result == [
            {"name": "<unnamed>", "module": None, "distribution": None, "version": None}
        ]

    def test_value_property_raising(self):
        class BadValueEP:
            name = "x"
            dist = None

            @property
            def value(self):
                raise RuntimeError("value boom")

        with eps_patch([BadValueEP()]):
            result = list_plugins()
        assert result[0]["name"] == "x"
        assert result[0]["module"] is None

    def test_dist_metadata_raising(self):
        dist = MagicMock()
        dist.name = "some-dist"
        dist.metadata.__getitem__.side_effect = RuntimeError("meta boom")
        ep = make_ep("p", dist=dist)
        with eps_patch([ep]):
            result = list_plugins()
        assert result[0]["distribution"] == "some-dist"
        assert result[0]["version"] is None

    def test_dist_metadata_ok(self):
        dist = MagicMock()
        dist.name = "some-dist"
        dist.metadata.__getitem__.return_value = "1.2.3"
        ep = make_ep("p", dist=dist)
        with eps_patch([ep]):
            result = list_plugins()
        assert result[0] == {
            "name": "p",
            "module": "pkg.mod:register",
            "distribution": "some-dist",
            "version": "1.2.3",
        }


class TestPluginsCmd:
    def test_malformed_listing_does_not_crash(self, capsys, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["model-clinic plugins"])
        fake = [{"name": None, "version": 123, "module": None}, {"name": "ok"}]
        with patch.object(plugins_cmd, "list_plugins", return_value=fake), \
            patch.object(plugins_cmd, "plugins_loaded", return_value=True), \
            patch.object(plugins_cmd, "load_plugins") as mock_load:
            plugins_cmd.main()
        mock_load.assert_not_called()  # already loaded: no re-register
        out = capsys.readouterr().out
        assert "<unnamed>" in out
        assert "ok" in out

    def test_load_failure_after_listing_is_warning_not_crash(self, capsys, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["model-clinic plugins"])
        fake = [{"name": "p", "version": None, "module": "m:f"}]
        with patch.object(plugins_cmd, "list_plugins", return_value=fake), \
            patch.object(plugins_cmd, "plugins_loaded", return_value=False), \
            patch.object(plugins_cmd, "load_plugins", side_effect=RuntimeError("boom")):
            plugins_cmd.main()
        captured = capsys.readouterr()
        assert "p" in captured.out
        assert "boom" in captured.err


def run_scaffold(monkeypatch, name, out_dir):
    monkeypatch.setattr(sys, "argv", ["new-plugin", name, "-o", str(out_dir)])
    new_plugin.main()


class TestScaffoldNames:
    @pytest.mark.parametrize(
        "bad",
        ["../evil", "a/b", "a.b", "123bad", "class", "has space", "", "-", "..", "model_clinic", "a\\b"],
    )
    def test_invalid_names_rejected_and_create_nothing(self, tmp_path, monkeypatch, bad):
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(SystemExit) as exc:
            run_scaffold(monkeypatch, bad, out)
        assert exc.value.code != 0
        assert list(out.iterdir()) == []
        assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]

    def test_hyphenated_name_normalized(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        run_scaffold(monkeypatch, "my-cool-pack", out)
        assert (out / "my_cool_pack" / "src" / "my_cool_pack" / "clinic_plugin.py").exists()

    def test_validated_name_helper(self):
        assert new_plugin._validated_name("good_one") == "good_one"
        assert new_plugin._validated_name("good-one") == "good_one"
        for bad in ["../evil", "class", "123", "a.b", "", "_", None]:
            assert new_plugin._validated_name(bad) is None


class TestScaffoldOverwrites:
    def test_write_refuses_to_overwrite(self, tmp_path):
        p = tmp_path / "f.txt"
        p.write_text("precious")
        with pytest.raises(FileExistsError):
            new_plugin._write(str(p), "overwritten")
        assert p.read_text() == "precious"

    def test_rerun_does_not_overwrite_existing_package(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        run_scaffold(monkeypatch, "good_one", out)
        target = out / "good_one" / "pyproject.toml"
        target.write_text("sentinel")
        with pytest.raises(SystemExit) as exc:
            run_scaffold(monkeypatch, "good_one", out)
        assert exc.value.code != 0
        assert target.read_text() == "sentinel"

    def test_existing_file_at_target_blocks_scaffold(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        out.mkdir()
        (out / "good_one").write_text("i am a file")
        with pytest.raises(SystemExit):
            run_scaffold(monkeypatch, "good_one", out)
        assert (out / "good_one").read_text() == "i am a file"

    def test_broken_symlink_at_target_blocks_scaffold(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        out.mkdir()
        link = out / "good_one"
        try:
            os.symlink(tmp_path / "missing-target", link)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable")
        with pytest.raises(SystemExit):
            run_scaffold(monkeypatch, "good_one", out)
        assert link.is_symlink()

    def test_output_dir_is_a_file_errors_cleanly(self, tmp_path, monkeypatch, capsys):
        f = tmp_path / "afile"
        f.write_text("data")
        with pytest.raises(SystemExit) as exc:
            run_scaffold(monkeypatch, "good_one", f)
        assert exc.value.code != 0
        assert f.read_text() == "data"
        assert "Traceback" not in capsys.readouterr().err

    def test_mid_write_failure_cleans_up_created_tree(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        real_write = new_plugin._write
        calls = {"n": 0}

        def flaky(path, content):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk full")
            return real_write(path, content)

        monkeypatch.setattr(new_plugin, "_write", flaky)
        with pytest.raises(SystemExit) as exc:
            run_scaffold(monkeypatch, "good_one", out)
        assert exc.value.code != 0
        assert not (out / "good_one").exists()

    def test_scaffold_creates_expected_files_with_valid_python(self, tmp_path, monkeypatch):
        out = tmp_path / "out"
        run_scaffold(monkeypatch, "good_one", out)
        plugin = out / "good_one" / "src" / "good_one" / "clinic_plugin.py"
        compile(plugin.read_text(), str(plugin), "exec")  # raises if malformed
        pyproject = (out / "good_one" / "pyproject.toml").read_text()
        assert 'good_one = "good_one.clinic_plugin:register"' in pyproject
        assert (out / "good_one" / "tests" / "test_plugin.py").exists()
        assert (out / "good_one" / "README.md").exists()

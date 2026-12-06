import os
import sys
import tempfile
import types
import unittest
from unittest import mock


if "folder_paths" not in sys.modules:
    try:
        import folder_paths  # noqa: F401
    except ImportError:
        folder_paths_stub = types.ModuleType("folder_paths")
        folder_paths_stub.models_dir = ""
        folder_paths_stub.get_folder_paths = lambda _key: []
        sys.modules["folder_paths"] = folder_paths_stub

import local_gguf_utils


def _touch(*parts):
    path = os.path.join(*parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("x")
    return path


class LocalGgufTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = temp.name
        self.models_dir = os.path.join(self.root, "models")
        os.makedirs(self.models_dir)
        self.registered = {}
        self.asked_keys = []

        def get_folder_paths(key):
            self.asked_keys.append(key)
            if key not in self.registered:
                raise KeyError(key)
            return self.registered[key]

        for patch in (
            mock.patch.object(local_gguf_utils.folder_paths, "models_dir", self.models_dir),
            mock.patch.object(local_gguf_utils.folder_paths, "get_folder_paths", get_folder_paths),
        ):
            patch.start()
            self.addCleanup(patch.stop)


class SearchDirectoryTests(LocalGgufTestCase):
    def test_registered_dirs_come_first_then_the_default_dir_once(self):
        extra_llm = os.path.join(self.root, "extra", "llm")
        extra_te = os.path.join(self.root, "extra", "te")
        self.registered = {
            "LLM": [extra_llm, extra_llm + os.sep],
            "llm": [extra_llm, os.path.join(self.models_dir, "LLM")],
            "text_encoders": [extra_te],
        }

        dirs = local_gguf_utils._get_search_dirs()

        self.assertEqual(
            dirs,
            [
                os.path.normpath(extra_llm),
                os.path.normpath(os.path.join(self.models_dir, "LLM")),
                os.path.normpath(extra_te),
                os.path.normpath(os.path.join(self.models_dir, "text_encoders")),
            ],
        )
        self.assertEqual(self.asked_keys, ["LLM", "llm", "text_encoders", "text_encoders"])

    def test_default_dir_is_not_listed_again_when_a_later_key_registers_it(self):
        default_llm = os.path.join(self.models_dir, "LLM")
        self.registered = {"text_encoders": [default_llm]}

        self.assertEqual(
            local_gguf_utils._get_search_dirs(),
            [os.path.normpath(default_llm), os.path.normpath(os.path.join(self.models_dir, "text_encoders"))],
        )


class DiscoveryTests(LocalGgufTestCase):
    def test_models_from_every_search_dir_are_listed_case_insensitively_sorted(self):
        # The first search dir is missing; discovery must go on to the others.
        self.registered = {"LLM": [os.path.join(self.root, "missing")]}
        _touch(self.models_dir, "LLM", "b-model.gguf")
        _touch(self.models_dir, "LLM", "notes.txt")
        _touch(self.models_dir, "text_encoders", "a-encoder.gguf")
        _touch(self.models_dir, "text_encoders", "Qwen-Small.gguf")

        # A plain sort would put "Qwen-Small" before "a-encoder".
        self.assertEqual(
            local_gguf_utils.discover_local_gguf_models(),
            ["LLM/b-model.gguf", "text_encoders/a-encoder.gguf", "text_encoders/Qwen-Small.gguf"],
        )
        self.assertEqual(
            local_gguf_utils.discover_local_gguf_models(qwen_only=True),
            ["text_encoders/Qwen-Small.gguf"],
        )

    def test_mmproj_files_are_sorted_case_insensitively(self):
        _touch(self.models_dir, "LLM", "mmproj-B.gguf")
        _touch(self.models_dir, "LLM", "mmproj-a.gguf")

        self.assertEqual(
            local_gguf_utils.discover_local_mmproj_files(),
            ["LLM/mmproj-a.gguf", "LLM/mmproj-B.gguf"],
        )

    def test_model_outside_models_dir_keeps_its_absolute_path(self):
        outside = os.path.join(self.root, "elsewhere", "m.gguf")

        self.assertEqual(local_gguf_utils.to_models_relative_path(outside), os.path.normpath(outside))

    def test_absolute_path_resolves_to_itself_and_relative_path_to_models_dir(self):
        outside = os.path.join(self.root, "elsewhere", "m.gguf")

        self.assertEqual(local_gguf_utils.resolve_local_gguf_path(outside), os.path.normpath(outside))
        self.assertEqual(
            local_gguf_utils.resolve_local_gguf_path("LLM/m.gguf"),
            os.path.normpath(os.path.join(self.models_dir, "LLM", "m.gguf")),
        )


class MmprojResolutionTests(LocalGgufTestCase):
    def setUp(self):
        super().setUp()
        self.model_path = _touch(self.models_dir, "LLM", "qwen", "model.gguf")

    def _resolve(self, selection):
        with mock.patch("builtins.print"):
            return local_gguf_utils.resolve_mmproj_path_for_model(self.model_path, selection)

    def test_auto_detect_and_not_required_selections_pass_through(self):
        self.assertIsNone(self._resolve(None))
        self.assertIsNone(self._resolve("(Auto-detect)"))
        self.assertEqual(self._resolve("(Not required)"), "(Not required)")

    def test_selected_mmproj_next_to_the_model_is_used(self):
        mmproj = _touch(self.models_dir, "LLM", "qwen", "mmproj-qwen.gguf")

        self.assertEqual(self._resolve("LLM/qwen/mmproj-qwen.gguf"), os.path.normpath(mmproj))

    def test_selected_mmproj_in_another_dir_falls_back_to_auto_detect(self):
        _touch(self.models_dir, "LLM", "other", "mmproj-other.gguf")

        self.assertIsNone(self._resolve("LLM/other/mmproj-other.gguf"))

    def test_missing_selection_uses_the_file_of_that_name_next_to_the_model(self):
        mmproj = _touch(self.models_dir, "LLM", "qwen", "mmproj-moved.gguf")

        self.assertEqual(self._resolve("LLM/old/mmproj-moved.gguf"), os.path.normpath(mmproj))

    def test_missing_selection_without_a_file_next_to_the_model_is_none(self):
        self.assertIsNone(self._resolve("LLM/old/mmproj-gone.gguf"))


if __name__ == "__main__":
    unittest.main()

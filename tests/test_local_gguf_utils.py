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


def _raise_key_error(_key):
    raise KeyError(_key)


class DiscoverLocalGgufModelsTests(unittest.TestCase):
    def test_split_gguf_lists_only_the_first_file(self):
        with tempfile.TemporaryDirectory() as models_dir:
            model_dir = os.path.join(models_dir, "LLM", "qwen4")
            os.makedirs(model_dir)
            for name in (
                "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
                "Qwen-Big-00003-OF-00003.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
                "Qwen3.8-27B-Q4_K_M.gguf",
            ):
                with open(os.path.join(model_dir, name), "w", encoding="utf-8") as f:
                    f.write("x")

            with (
                mock.patch.object(local_gguf_utils.folder_paths, "models_dir", models_dir),
                mock.patch.object(
                    local_gguf_utils.folder_paths, "get_folder_paths", _raise_key_error
                ),
            ):
                models = local_gguf_utils.discover_local_gguf_models(qwen_only=True)
                mmprojs = local_gguf_utils.discover_local_mmproj_files()

        self.assertEqual(
            models,
            [
                "LLM/qwen4/Qwen3.8-27B-Q4_K_M.gguf",
                "LLM/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            ],
        )
        self.assertEqual(mmprojs, ["LLM/qwen4/mmproj-Qwen4-35B-A3B-BF16.gguf"])

    def test_is_secondary_gguf_split(self):
        self.assertFalse(local_gguf_utils.is_secondary_gguf_split("Model-00001-of-00002.gguf"))
        self.assertTrue(local_gguf_utils.is_secondary_gguf_split("Model-00002-of-00002.gguf"))
        self.assertFalse(local_gguf_utils.is_secondary_gguf_split("Model-Q4_K_M.gguf"))


if __name__ == "__main__":
    unittest.main()

import sys
import types
import unittest
from unittest import mock


if "numpy" not in sys.modules:
    try:
        import numpy  # noqa: F401
    except ImportError:
        numpy_stub = types.ModuleType("numpy")
        numpy_stub.uint8 = int
        sys.modules["numpy"] = numpy_stub

if "PIL" not in sys.modules:
    try:
        import PIL  # noqa: F401
    except ImportError:
        pil_stub = types.ModuleType("PIL")
        image_stub = types.ModuleType("PIL.Image")
        image_stub.Image = type("Image", (), {})
        image_stub.LANCZOS = object()
        pil_stub.Image = image_stub
        sys.modules["PIL"] = pil_stub
        sys.modules["PIL.Image"] = image_stub

if "folder_paths" not in sys.modules:
    try:
        import folder_paths  # noqa: F401
    except ImportError:
        folder_paths_stub = types.ModuleType("folder_paths")
        folder_paths_stub.models_dir = ""
        folder_paths_stub.get_folder_paths = lambda _key: []
        sys.modules["folder_paths"] = folder_paths_stub

if "llama_cpp" not in sys.modules:
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        llama_cpp_stub = types.ModuleType("llama_cpp")
        chat_format_stub = types.ModuleType("llama_cpp.llama_chat_format")

        class ImportOnlyLlama:
            pass

        class ImportOnlyHandler:
            def __init__(self, mmproj_path):
                self.mmproj_path = mmproj_path

        llama_cpp_stub.Llama = ImportOnlyLlama
        chat_format_stub.Qwen25VLChatHandler = ImportOnlyHandler
        chat_format_stub.Qwen3VLChatHandler = ImportOnlyHandler
        chat_format_stub.Qwen35ChatHandler = ImportOnlyHandler
        sys.modules["llama_cpp"] = llama_cpp_stub
        sys.modules["llama_cpp.llama_chat_format"] = chat_format_stub

import vision_llm_node


class GGUFModelManagerTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        events = self.events

        class FakeQwen3Handler:
            def __init__(self, mmproj_path):
                events.append(("handler", mmproj_path))

        def fake_llama(**kwargs):
            events.append(("llama", kwargs))
            return types.SimpleNamespace(kwargs=kwargs)

        self.patchers = [
            mock.patch.object(vision_llm_node, "LLAMA_CPP_AVAILABLE", True),
            mock.patch.object(vision_llm_node, "QWEN2_AVAILABLE", False),
            mock.patch.object(vision_llm_node, "QWEN3_AVAILABLE", True),
            mock.patch.object(vision_llm_node, "QWEN35_AVAILABLE", False),
            mock.patch.object(vision_llm_node, "Qwen3VLChatHandler", FakeQwen3Handler),
            mock.patch.object(vision_llm_node, "Llama", fake_llama),
            mock.patch.object(vision_llm_node.os.path, "exists", return_value=True),
        ]
        for patcher in self.patchers:
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_qwen38_filename_detection_does_not_match_qwen3_8b(self):
        manager = vision_llm_node.GGUFModelManager()

        self.assertTrue(manager._infer_is_qwen35("Qwen3.8-27B-Q4_K_M.gguf"))
        self.assertTrue(manager._infer_is_qwen35("qwen38-27b-q8_0.gguf"))
        self.assertFalse(manager._infer_is_qwen35("Qwen3-8B-Q4_K_M.gguf"))

    def test_qwen38_uses_qwen35_handler_with_existing_non_thinking_defaults(self):
        events = self.events

        class FakeQwen35Handler:
            def __init__(self, mmproj_path, enable_thinking, image_min_tokens):
                events.append(
                    (
                        "qwen35_handler",
                        mmproj_path,
                        enable_thinking,
                        image_min_tokens,
                    )
                )

        with (
            mock.patch.object(vision_llm_node, "QWEN35_AVAILABLE", True),
            mock.patch.object(vision_llm_node, "Qwen35ChatHandler", FakeQwen35Handler),
        ):
            model = vision_llm_node.GGUFModelManager().load_model(
                "Qwen3.8-27B-Q4_K_M.gguf",
                "mmproj-Qwen3.8-27B-BF16.gguf",
            )

        self.assertEqual(
            self.events[0],
            (
                "qwen35_handler",
                "mmproj-Qwen3.8-27B-BF16.gguf",
                False,
                1024,
            ),
        )
        self.assertIn("chat_handler", model.kwargs)

    def test_qwen38_auto_detects_family_prefixed_mmproj(self):
        manager = vision_llm_node.GGUFModelManager()

        with mock.patch.object(
            vision_llm_node.os,
            "listdir",
            return_value=["mmproj-Qwen3.8-27B-BF16.gguf"],
        ):
            mmproj_path = manager._auto_detect_mmproj(
                "models/Qwen3.8-27B-Q4_K_M.gguf"
            )

        self.assertEqual(
            vision_llm_node.os.path.basename(mmproj_path),
            "mmproj-Qwen3.8-27B-BF16.gguf",
        )

    def test_qwen38_missing_mmproj_has_family_specific_error(self):
        manager = vision_llm_node.GGUFModelManager()

        with mock.patch.object(manager, "_auto_detect_mmproj", return_value=None):
            with self.assertRaisesRegex(
                ValueError,
                r"Qwen3\.5/3\.6/3\.8 requires mmproj file",
            ):
                manager.load_model("Qwen3.8-27B-Q4_K_M.gguf")

    def test_same_signature_reuses_model_without_constructing_handler(self):
        manager = vision_llm_node.GGUFModelManager()

        first = manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")
        second = manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")

        self.assertIs(second, first)
        self.assertEqual(
            [event[0] for event in self.events],
            ["handler", "llama"],
        )

    def test_switch_unloads_before_constructing_next_handler(self):
        events = self.events

        class RecordingManager(vision_llm_node.GGUFModelManager):
            def unload_model(self):
                events.append(("unload", self.current_model_path))
                super().unload_model()

        manager = RecordingManager()
        manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")
        self.events.clear()

        manager.load_model("qwen3-vl-model-b.gguf", "mmproj-b.gguf")

        self.assertEqual(
            [event[0] for event in self.events],
            ["unload", "handler", "llama"],
        )

    def test_context_change_triggers_unload_before_handler_construction(self):
        events = self.events

        class RecordingManager(vision_llm_node.GGUFModelManager):
            def unload_model(self):
                events.append(("unload", self.current_model_path))
                super().unload_model()

        manager = RecordingManager()
        manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf", n_ctx=4096)
        self.events.clear()

        manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf", n_ctx=8192)

        self.assertEqual(
            [event[0] for event in self.events],
            ["unload", "handler", "llama"],
        )

    def test_mmproj_change_triggers_unload_before_handler_construction(self):
        events = self.events

        class RecordingManager(vision_llm_node.GGUFModelManager):
            def unload_model(self):
                events.append(("unload", self.current_model_path))
                super().unload_model()

        manager = RecordingManager()
        manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")
        self.events.clear()

        manager.load_model("qwen3-vl-model-a.gguf", "mmproj-b.gguf")

        self.assertEqual(
            [event[0] for event in self.events],
            ["unload", "handler", "llama"],
        )

    def test_text_only_configuration_never_constructs_handler(self):
        manager = vision_llm_node.GGUFModelManager()

        first = manager.load_model("qwen3-vl-text-model.gguf", "(Not required)")
        second = manager.load_model("qwen3-vl-text-model.gguf", "(Not required)")

        self.assertIs(second, first)
        self.assertEqual([event[0] for event in self.events], ["llama"])
        self.assertNotIn("chat_handler", first.kwargs)

    def test_handler_failure_falls_back_and_reuses_text_only_model(self):
        events = self.events

        class FailingHandler:
            def __init__(self, mmproj_path):
                events.append(("handler", mmproj_path))
                raise RuntimeError("handler failed")

        manager = vision_llm_node.GGUFModelManager()
        with mock.patch.object(vision_llm_node, "Qwen3VLChatHandler", FailingHandler):
            first = manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")
            second = manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")

        self.assertIs(second, first)
        self.assertIsNone(manager.chat_handler)
        self.assertEqual([event[0] for event in self.events], ["handler", "llama"])
        self.assertNotIn("chat_handler", first.kwargs)

    def test_model_load_failure_clears_manager_state(self):
        manager = vision_llm_node.GGUFModelManager()

        with mock.patch.object(
            vision_llm_node,
            "Llama",
            side_effect=RuntimeError("model load failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "model load failed"):
                manager.load_model("qwen3-vl-model-a.gguf", "mmproj-a.gguf")

        self.assertIsNone(manager.model)
        self.assertIsNone(manager.chat_handler)
        self.assertIsNone(manager.current_model_path)
        self.assertIsNone(manager.current_mmproj_path)
        self.assertIsNone(manager._signature)


if __name__ == "__main__":
    unittest.main()

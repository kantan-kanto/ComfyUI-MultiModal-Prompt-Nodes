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
        chat_format_stub.GenericMTMDChatHandler = ImportOnlyHandler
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
            mock.patch.object(vision_llm_node, "QWEN4_AVAILABLE", False),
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

    def test_qwen4_filename_detection(self):
        manager = vision_llm_node.GGUFModelManager()

        self.assertTrue(
            manager._infer_is_qwen4("qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        )
        self.assertFalse(manager._infer_is_qwen4("Qwen3.8-27B-Q4_K_M.gguf"))
        self.assertFalse(manager._infer_is_qwen35("Qwen4-35B-A3B-Q4_K_M.gguf"))

    def test_qwen4_uses_generic_handler_with_reasoning_effort_off(self):
        events = self.events

        class FakeGenericHandler:
            def __init__(self, chat_format, mmproj_path, **kwargs):
                events.append(("generic_handler", chat_format, mmproj_path, kwargs))

        with (
            mock.patch.object(vision_llm_node, "QWEN4_AVAILABLE", True),
            mock.patch.object(
                vision_llm_node, "GenericMTMDChatHandler", FakeGenericHandler, create=True
            ),
        ):
            model = vision_llm_node.GGUFModelManager().load_model(
                "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
            )

        self.assertEqual(
            self.events[0],
            (
                "generic_handler",
                None,
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
                {
                    "extra_template_arguments": {"reasoning_effort": "off"},
                    "image_min_tokens": 1024,
                },
            ),
        )
        self.assertIn("chat_handler", model.kwargs)

    def test_qwen4_auto_detects_family_prefixed_mmproj(self):
        manager = vision_llm_node.GGUFModelManager()

        with mock.patch.object(
            vision_llm_node.os,
            "listdir",
            return_value=["mmproj-Qwen4-35B-A3B-BF16.gguf", "mmproj-Qwen3.8-27B-BF16.gguf"],
        ):
            mmproj_path = manager._auto_detect_mmproj(
                "models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            )

        self.assertEqual(
            vision_llm_node.os.path.basename(mmproj_path),
            "mmproj-Qwen4-35B-A3B-BF16.gguf",
        )

    def test_qwen4_missing_mmproj_has_family_specific_error(self):
        manager = vision_llm_node.GGUFModelManager()

        with mock.patch.object(manager, "_auto_detect_mmproj", return_value=None):
            with self.assertRaisesRegex(ValueError, r"Qwen4 requires mmproj file"):
                manager.load_model("Qwen4-35B-A3B-Q4_K_M.gguf")

    def test_qwen4_text_only_renders_template_with_reasoning_effort_off(self):
        calls = []

        with mock.patch.object(
            vision_llm_node,
            "_install_template_arguments_chat_handler",
            side_effect=lambda llm, arguments: calls.append((llm, arguments)) or True,
        ):
            model = vision_llm_node.GGUFModelManager().load_model(
                "Qwen4-35B-A3B-Q4_K_M.gguf",
                "(Not required)",
            )

        self.assertEqual(calls, [(model, {"reasoning_effort": "off"})])
        self.assertNotIn("chat_handler", model.kwargs)

    def test_qwen4_vision_handler_failure_still_turns_thinking_off_in_text_only_fallback(self):
        calls = []

        class FailingGenericHandler:
            def __init__(self, chat_format, mmproj_path, **kwargs):
                raise RuntimeError("handler failed")

        with (
            mock.patch.object(vision_llm_node, "QWEN4_AVAILABLE", True),
            mock.patch.object(
                vision_llm_node, "GenericMTMDChatHandler", FailingGenericHandler, create=True
            ),
            mock.patch.object(
                vision_llm_node,
                "_install_template_arguments_chat_handler",
                side_effect=lambda llm, arguments: calls.append(arguments) or True,
            ),
        ):
            vision_llm_node.GGUFModelManager().load_model(
                "Qwen4-35B-A3B-Q4_K_M.gguf",
                "mmproj-Qwen4-35B-A3B-BF16.gguf",
            )

        self.assertEqual(calls, [{"reasoning_effort": "off"}])

    def test_qwen35_family_text_only_turns_thinking_off(self):
        for model_name in (
            "Qwen3.5-9B-Q8_0.gguf",
            "Qwen3.6-35B-A3B-Q4_K_M.gguf",
            "Qwen3.8-27B-Q4_K_M.gguf",
        ):
            with self.subTest(model_name=model_name):
                with mock.patch.object(
                    vision_llm_node, "_install_template_arguments_chat_handler"
                ) as install:
                    model = vision_llm_node.GGUFModelManager().load_model(
                        model_name,
                        "(Not required)",
                    )

                install.assert_called_once_with(model, {"enable_thinking": False})

    def test_qwen35_family_vision_keeps_the_handler_without_template_arguments(self):
        class FakeQwen35Handler:
            def __init__(self, **kwargs):
                pass

        with (
            mock.patch.object(vision_llm_node, "QWEN35_AVAILABLE", True),
            mock.patch.object(
                vision_llm_node, "Qwen35ChatHandler", FakeQwen35Handler, create=True
            ),
            mock.patch.object(
                vision_llm_node, "_install_template_arguments_chat_handler"
            ) as install,
        ):
            model = vision_llm_node.GGUFModelManager().load_model(
                "Qwen3.8-27B-Q4_K_M.gguf",
                "mmproj-Qwen3.8-27B-BF16.gguf",
            )

        install.assert_not_called()
        self.assertIn("chat_handler", model.kwargs)

    def test_other_text_only_models_keep_the_default_chat_handler(self):
        with mock.patch.object(
            vision_llm_node, "_install_template_arguments_chat_handler"
        ) as install:
            vision_llm_node.GGUFModelManager().load_model(
                "Qwen3VL-8B-Instruct-Q8_0.gguf",
                "(Not required)",
            )

        install.assert_not_called()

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



class TemplateArgumentsChatHandlerTests(unittest.TestCase):
    def _fake_llm(self, metadata):
        return types.SimpleNamespace(
            metadata=metadata,
            _model=types.SimpleNamespace(token_get_text=lambda token_id: f"<tok{token_id}>"),
            token_eos=lambda: 2,
            token_bos=lambda: -1,
            token_eot=lambda: -1,
            chat_handler=None,
        )

    def _fake_chat_format_module(self, formatter_calls):
        module = types.ModuleType("llama_cpp.llama_chat_format")

        class FakeFormatter:
            def __init__(self, **kwargs):
                formatter_calls.append(("init", kwargs))

            def __call__(self, **kwargs):
                formatter_calls.append(("render", kwargs))
                return "rendered"

        module.Jinja2ChatFormatter = FakeFormatter
        module.chat_formatter_to_chat_completion_handler = lambda formatter: formatter
        return module

    def test_text_only_handler_adds_template_arguments_to_every_render(self):
        formatter_calls = []
        llm = self._fake_llm({"tokenizer.chat_template": "TEMPLATE"})

        with mock.patch.dict(
            sys.modules,
            {"llama_cpp.llama_chat_format": self._fake_chat_format_module(formatter_calls)},
        ):
            installed = vision_llm_node._install_template_arguments_chat_handler(
                llm, {"reasoning_effort": "off"}
            )
            llm.chat_handler(messages=[{"role": "user", "content": "hi"}])

        self.assertTrue(installed)
        self.assertEqual(
            formatter_calls[0],
            (
                "init",
                {
                    "template": "TEMPLATE",
                    "eos_token": "<tok2>",
                    "bos_token": "",
                    "stop_token_ids": [2],
                },
            ),
        )
        self.assertEqual(
            formatter_calls[1],
            (
                "render",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "off",
                },
            ),
        )

    def test_text_only_handler_keeps_default_when_model_has_no_template(self):
        llm = self._fake_llm({})

        with mock.patch.dict(
            sys.modules,
            {"llama_cpp.llama_chat_format": self._fake_chat_format_module([])},
        ):
            installed = vision_llm_node._install_template_arguments_chat_handler(
                llm, {"reasoning_effort": "off"}
            )

        self.assertFalse(installed)
        self.assertIsNone(llm.chat_handler)


if __name__ == "__main__":
    unittest.main()

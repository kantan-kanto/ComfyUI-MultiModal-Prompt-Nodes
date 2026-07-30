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

if "dashscope" not in sys.modules:
    try:
        import dashscope  # noqa: F401
    except ImportError:
        dashscope_stub = types.ModuleType("dashscope")
        dashscope_stub.base_http_api_url = ""
        dashscope_stub.Generation = types.SimpleNamespace()
        dashscope_stub.MultiModalConversation = types.SimpleNamespace()
        sys.modules["dashscope"] = dashscope_stub

if "comfy_execution.graph" not in sys.modules:
    graph_stub = types.ModuleType("comfy_execution.graph")
    graph_stub.ExecutionBlocker = type("ExecutionBlocker", (), {})
    comfy_execution_stub = types.ModuleType("comfy_execution")
    comfy_execution_stub.graph = graph_stub
    sys.modules["comfy_execution"] = comfy_execution_stub
    sys.modules["comfy_execution.graph"] = graph_stub

import wan_nodes


class WanCloudLanguageRoutingTests(unittest.TestCase):
    def test_kana_only_auto_routes_t2v_to_chinese(self):
        calls = []

        def fake_api(prompt, **kwargs):
            calls.append(kwargs)
            return "少女缓慢地看向镜头"

        with mock.patch.object(wan_nodes, "api", side_effect=fake_api):
            result = wan_nodes.polish_prompt_wan(
                "key",
                "ゆっくりカメラをみる",
                task_type="t2v",
                max_retries=1,
                target_language="auto",
            )

        self.assertEqual(result, "少女缓慢地看向镜头")
        self.assertEqual(calls[0]["language"], "zh")

    def test_correction_failure_does_not_repeat_successful_enhancement(self):
        enhancement_calls = 0
        correction_calls = 0

        def fake_api(prompt, **kwargs):
            nonlocal enhancement_calls
            enhancement_calls += 1
            return "A girl slowly looks at the camera"

        def fake_correction(*args, **kwargs):
            nonlocal correction_calls
            correction_calls += 1
            raise ValueError("invalid correction response")

        with (
            mock.patch.object(wan_nodes, "api", side_effect=fake_api),
            mock.patch.object(
                wan_nodes,
                "translate_wan_output_to_zh_api",
                side_effect=fake_correction,
            ),
        ):
            with self.assertRaises(ValueError):
                wan_nodes.polish_prompt_wan(
                    "key",
                    "少女がゆっくりカメラを見る",
                    task_type="t2v",
                    max_retries=3,
                    target_language="zh",
                )

        self.assertEqual(enhancement_calls, 1)
        self.assertEqual(correction_calls, 1)

    def test_kana_only_auto_routes_i2v_to_chinese(self):
        calls = []

        def fake_api_with_image(prompt, image, **kwargs):
            calls.append(kwargs)
            return "少女缓慢地看向镜头"

        with mock.patch.object(
            wan_nodes,
            "api_with_image",
            side_effect=fake_api_with_image,
        ):
            result = wan_nodes.polish_prompt_wan(
                "key",
                "ゆっくりカメラをみる",
                task_type="i2v",
                image=[object()],
                max_retries=1,
                target_language="auto",
            )

        self.assertEqual(result, "少女缓慢地看向镜头")
        self.assertEqual(calls[0]["language"], "zh")

    def test_explicit_english_overrides_japanese_detection(self):
        calls = []

        def fake_api(prompt, **kwargs):
            calls.append(kwargs)
            return "A girl slowly looks at the camera"

        with mock.patch.object(wan_nodes, "api", side_effect=fake_api):
            wan_nodes.polish_prompt_wan(
                "key",
                "少女がゆっくりカメラを見る",
                task_type="t2v",
                max_retries=1,
                target_language="en",
            )

        self.assertEqual(calls[0]["language"], "en")

    def test_t2v_api_uses_explicit_language_for_system_prompt(self):
        captured = {}
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="result")
                    )
                ]
            ),
        )

        def fake_call(**kwargs):
            captured.update(kwargs)
            return response

        model = next(iter(wan_nodes.QWEN_API_MODEL_IDS))
        with mock.patch.object(
            wan_nodes.dashscope.Generation,
            "call",
            side_effect=fake_call,
            create=True,
        ):
            wan_nodes.api(
                "ゆっくりカメラをみる",
                model=model,
                api_key="key",
                language="zh",
            )

        self.assertEqual(
            captured["messages"][0]["content"],
            wan_nodes.WAN_T2V_SYSTEM_PROMPT_ZH,
        )

    def test_t2v_api_defaults_to_auto_for_chinese_prompt(self):
        captured = {}
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="result")
                    )
                ]
            ),
        )

        def fake_call(**kwargs):
            captured.update(kwargs)
            return response

        model = next(iter(wan_nodes.QWEN_API_MODEL_IDS))
        with mock.patch.object(
            wan_nodes.dashscope.Generation,
            "call",
            side_effect=fake_call,
            create=True,
        ):
            wan_nodes.api(
                "少女缓慢地看向镜头",
                model=model,
                api_key="key",
            )

        self.assertEqual(
            captured["messages"][0]["content"],
            wan_nodes.WAN_T2V_SYSTEM_PROMPT_ZH,
        )

    def test_i2v_api_uses_explicit_language_for_system_prompt(self):
        captured = {}
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=[{"text": "result"}]
                        )
                    )
                ]
            ),
        )

        def fake_call(**kwargs):
            captured.update(kwargs)
            return response

        model = next(iter(wan_nodes.QWEN_API_VISION_MODEL_IDS))
        with mock.patch.object(
            wan_nodes.dashscope.MultiModalConversation,
            "call",
            side_effect=fake_call,
            create=True,
        ):
            wan_nodes.api_with_image(
                "ゆっくりカメラをみる",
                [],
                model=model,
                api_key="key",
                language="zh",
            )

        self.assertEqual(
            captured["messages"][0]["content"],
            wan_nodes.WAN_I2V_SYSTEM_PROMPT_ZH,
        )

    def test_i2v_api_defaults_to_auto_for_chinese_prompt(self):
        captured = {}
        response = types.SimpleNamespace(
            status_code=200,
            output=types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(
                            content=[{"text": "result"}]
                        )
                    )
                ]
            ),
        )

        def fake_call(**kwargs):
            captured.update(kwargs)
            return response

        model = next(iter(wan_nodes.QWEN_API_VISION_MODEL_IDS))
        with mock.patch.object(
            wan_nodes.dashscope.MultiModalConversation,
            "call",
            side_effect=fake_call,
            create=True,
        ):
            wan_nodes.api_with_image(
                "少女缓慢地看向镜头",
                [],
                model=model,
                api_key="key",
            )

        self.assertEqual(
            captured["messages"][0]["content"],
            wan_nodes.WAN_I2V_SYSTEM_PROMPT_ZH,
        )

    def test_chinese_correction_passes_explicit_language(self):
        calls = []

        def fake_api(prompt, **kwargs):
            calls.append(kwargs)
            return "少女缓慢地看向镜头"

        with mock.patch.object(wan_nodes, "api", side_effect=fake_api):
            result = wan_nodes.translate_wan_output_to_zh_api(
                "key",
                "A girl slowly looks at the camera",
                model="qwen3.7-plus",
                task_type="t2v",
            )

        self.assertEqual(result, "少女缓慢地看向镜头")
        self.assertEqual(calls[0]["language"], "zh")

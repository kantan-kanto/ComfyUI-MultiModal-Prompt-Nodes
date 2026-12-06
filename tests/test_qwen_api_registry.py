import unittest
from types import SimpleNamespace

from qwen_api_models import (
    QWEN_API_MODEL_IDS,
    QWEN_API_MODELS,
    QWEN_API_MULTIMODAL_ENDPOINT_MODEL_IDS,
    QWEN_API_RETIRED_MODEL_IDS,
    QWEN_API_THINKING_CONTROL_MODEL_IDS,
    QWEN_API_VISION_MODEL_IDS,
    QwenAPIModel,
    get_api_model_spec,
)
from qwen_api_utils import call_qwen_api, extract_qwen_api_response_text


_QWEN3_MODELS = [
    "qwen3.8-max",
    "qwen3.8-2.4t-a95b",
    "qwen3.7-plus",
    "qwen3.7-flash",
    "qwen3.7-max",
    "qwen3.7-max-2026-06-08",
    "qwen3.7-plus-2026-05-26",
    "qwen3.7-flash-2026-07-15",
    "qwen3.7-max-2026-05-20",
    "qwen3.6-plus",
    "qwen3.6-flash",
    "qwen3.6-plus-2026-04-02",
    "qwen3.6-flash-2026-04-16",
    "qwen3.6-35b-a3b",
]
_TEXT_ONLY_MODELS = {
    "qwen3.8-2.4t-a95b",
    "qwen3.7-max",
    "qwen3.7-max-2026-05-20",
    "qwen-plus",
    "qwen-max",
    "qwen-plus-latest",
    "qwen-turbo",
}


class QwenAPIRegistryTests(unittest.TestCase):
    # Saved workflows store these labels (AGENTS.md, Saved-Workflow Compatibility).
    def test_selectable_model_labels_are_unchanged(self):
        self.assertEqual(
            QWEN_API_MODELS,
            _QWEN3_MODELS
            + [
                "qwen-plus",
                "qwen-max",
                "qwen-plus-latest",
                "qwen-vl-max (deprecated: offline scheduled 2026-10-10; use qwen3.7-plus)",
                "qwen-vl-plus (deprecated: offline scheduled 2026-10-10; use qwen3.7-plus)",
                "qwen-turbo (deprecated: offline scheduled 2026-10-10; use qwen3.7-flash)",
            ],
        )

    def test_vision_models_use_the_multimodal_endpoint_and_text_models_do_not(self):
        vision_models = QWEN_API_MODEL_IDS - _TEXT_ONLY_MODELS

        self.assertEqual(QWEN_API_VISION_MODEL_IDS, vision_models)
        self.assertEqual(QWEN_API_MULTIMODAL_ENDPOINT_MODEL_IDS, vision_models)

    def test_only_qwen3_models_get_thinking_control(self):
        self.assertEqual(QWEN_API_THINKING_CONTROL_MODEL_IDS, set(_QWEN3_MODELS))

    def test_retired_model_ids_are_listed(self):
        self.assertEqual(
            QWEN_API_RETIRED_MODEL_IDS,
            {"qwen-vl-max-latest", "qwen-vl-max-2025-08-13", "qwen-vl-max-2025-04-08", "qwen-max-latest"},
        )

    def test_model_defaults_are_a_text_model_on_the_generation_endpoint(self):
        model = QwenAPIModel("x")

        self.assertEqual(
            (model.supports_vision, model.endpoint, model.supports_thinking_control, model.ui_label),
            (False, "generation", False, "x"),
        )

    def test_retirement_label_without_replacement_has_no_use_hint(self):
        model = QwenAPIModel("x", retirement_date="2027-01-01")

        self.assertEqual(model.ui_label, "x (deprecated: offline scheduled 2027-01-01)")

    def test_spec_is_found_from_a_label_or_an_id(self):
        label = "qwen-turbo (deprecated: offline scheduled 2026-10-10; use qwen3.7-flash)"

        self.assertEqual(get_api_model_spec(label).model_id, "qwen-turbo")
        self.assertEqual(get_api_model_spec("qwen-plus").model_id, "qwen-plus")
        self.assertIsNone(get_api_model_spec("unknown-model"))


class FakeEndpoint:
    def __init__(self):
        self.calls = []

    def call(self, **kwargs):
        self.calls.append(kwargs)
        return "response"


class QwenAPICallTests(unittest.TestCase):
    def setUp(self):
        self.generation = FakeEndpoint()
        self.multimodal = FakeEndpoint()
        self.dashscope = SimpleNamespace(Generation=self.generation, MultiModalConversation=self.multimodal)

    def _call(self, model, messages, **kwargs):
        return call_qwen_api(self.dashscope, api_key="test-key", model=model, messages=messages, **kwargs)

    def test_text_model_gets_the_messages_as_given_without_thinking_control(self):
        messages = [{"role": "user", "content": "hello"}]

        result = self._call("qwen-plus", messages)

        self.assertEqual(result, "response")
        self.assertEqual(self.multimodal.calls, [])
        self.assertEqual(
            self.generation.calls,
            [
                {
                    "api_key": "test-key",
                    "model": "qwen-plus",
                    "messages": messages,
                    "result_format": "message",
                    "response_format": None,
                }
            ],
        )

    def test_deprecated_label_is_sent_as_its_model_id(self):
        self._call("qwen-turbo (deprecated: offline scheduled 2026-10-10; use qwen3.7-flash)", [])

        self.assertEqual(self.generation.calls[0]["model"], "qwen-turbo")

    def test_multimodal_call_wraps_only_non_system_text_content(self):
        image_content = [{"image": "data:image/png;base64,AAAA"}, {"text": "describe"}]
        messages = [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
            {"role": "user", "content": image_content},
        ]

        self._call("qwen-plus", messages, force_multimodal=True)

        self.assertEqual(self.generation.calls, [])
        self.assertEqual(
            self.multimodal.calls[0]["messages"],
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"text": "hello"}]},
                {"role": "user", "content": image_content},
            ],
        )
        self.assertEqual(messages[1]["content"], "hello")

    def test_thinking_control_model_has_thinking_turned_off(self):
        self._call("qwen3.7-max", [])

        self.assertIs(self.generation.calls[0]["enable_thinking"], False)


class QwenAPIResponseTextTests(unittest.TestCase):
    def test_first_choice_is_read(self):
        response = {"output": {"choices": [{"message": {"content": "first"}}, {"message": {"content": "second"}}]}}

        self.assertEqual(extract_qwen_api_response_text(response), "first")

    def test_output_text_is_used_when_choices_hold_no_text(self):
        for choices in ([], [{"message": {"content": [{"image": "x"}]}}], [{"message": {"content": None}}]):
            with self.subTest(choices=choices):
                response = {"output": {"choices": choices, "text": "fallback"}}

                self.assertEqual(extract_qwen_api_response_text(response), "fallback")

    def test_response_without_text_is_an_error(self):
        for response in ({"output": {"choices": []}}, {"output": None}, SimpleNamespace()):
            with self.subTest(response=response):
                with self.assertRaisesRegex(ValueError, "did not contain text output"):
                    extract_qwen_api_response_text(response)


if __name__ == "__main__":
    unittest.main()

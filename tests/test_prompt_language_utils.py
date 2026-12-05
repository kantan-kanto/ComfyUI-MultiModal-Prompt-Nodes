import unittest

from prompt_language_utils import (
    append_prompt_suffix,
    build_enhancement_user_prompt,
    build_language_correction_messages,
    detect_input_language,
    ensure_output_language,
    is_output_language_valid,
    protect_source_quoted_literals,
    resolve_output_language,
    restore_protected_literals,
    strip_echoed_prompt_heading,
)


class PromptLanguageUtilsTests(unittest.TestCase):
    def test_appends_english_suffix_with_comma_separator(self):
        self.assertEqual(
            append_prompt_suffix(
                "A cinematic portrait",
                "Ultra HD, 4K, cinematic composition",
                "en",
            ),
            "A cinematic portrait, Ultra HD, 4K, cinematic composition",
        )

    def test_appends_chinese_suffix_with_fullwidth_comma(self):
        self.assertEqual(
            append_prompt_suffix("电影感肖像", "超清，4K，电影级构图", "zh"),
            "电影感肖像，超清，4K，电影级构图",
        )

    def test_does_not_duplicate_existing_comma(self):
        cases = [
            ("A cinematic portrait,", "Ultra HD", "en", "A cinematic portrait, Ultra HD"),
            ("电影感肖像，", "超清", "zh", "电影感肖像，超清"),
        ]
        for prompt, suffix, language, expected in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    append_prompt_suffix(prompt, suffix, language),
                    expected,
                )

    def test_preserves_existing_sentence_terminator(self):
        cases = [
            ("A cinematic portrait.", "Ultra HD", "en", "A cinematic portrait. Ultra HD"),
            ("电影感肖像。", "超清", "zh", "电影感肖像。超清"),
            ("A cinematic portrait!", "Ultra HD", "en", "A cinematic portrait! Ultra HD"),
            ("电影感肖像！", "超清", "zh", "电影感肖像！超清"),
        ]
        for prompt, suffix, language, expected in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(
                    append_prompt_suffix(prompt, suffix, language),
                    expected,
                )

    def test_suffix_join_handles_whitespace_and_empty_values(self):
        self.assertEqual(
            append_prompt_suffix("  portrait  ", "  Ultra HD  ", "en"),
            "portrait, Ultra HD",
        )
        self.assertEqual(append_prompt_suffix("", " Ultra HD ", "en"), "Ultra HD")
        self.assertEqual(append_prompt_suffix(" portrait ", "", "en"), "portrait")

    def test_suffix_join_rejects_unsupported_language(self):
        with self.assertRaisesRegex(ValueError, "Unsupported output language"):
            append_prompt_suffix("portrait", "Ultra HD", "ja")

    def test_detects_japanese_before_han(self):
        self.assertEqual(detect_input_language("少女がカメラを見る"), "ja")

    def test_detects_kana_only_japanese(self):
        self.assertEqual(detect_input_language("ゆっくりカメラをみる"), "ja")

    def test_detects_chinese(self):
        self.assertEqual(detect_input_language("少女看向镜头"), "zh")

    def test_detects_english(self):
        self.assertEqual(detect_input_language("A girl looks at the camera"), "en")

    def test_explicit_output_language_wins(self):
        self.assertEqual(resolve_output_language("en", "ja"), "en")
        self.assertEqual(resolve_output_language("zh", "en"), "zh")

    def test_auto_preserves_supported_routing(self):
        self.assertEqual(resolve_output_language("auto", "ja"), "zh")
        self.assertEqual(resolve_output_language("auto", "zh"), "zh")
        self.assertEqual(resolve_output_language("auto", "en"), "en")

    def test_english_requirements_follow_user_input(self):
        prompt = build_enhancement_user_prompt("日本語の入力", "en")
        expected_requirements = (
            "Output Requirements:\n"
            "Write the enhanced prompt entirely in English, regardless of the input language.\n"
            "Output only the final result without explanation."
        )
        self.assertIn(expected_requirements, prompt)
        self.assertLess(prompt.index("User Input:"), prompt.index("Output Requirements:"))
        self.assertLess(prompt.index("Output Requirements:"), prompt.index("Rewritten Prompt:"))

    def test_chinese_requirements_use_agreed_wording(self):
        prompt = build_enhancement_user_prompt("日本語の入力", "zh")
        self.assertIn(
            "无论输入使用何种语言，都必须仅使用简体中文输出增强后的提示词。\n"
            "只输出最终结果，不要解释。",
            prompt,
        )

    def test_chinese_validation_rejects_japanese(self):
        self.assertTrue(is_output_language_valid("少女看向镜头。", "zh"))
        self.assertFalse(is_output_language_valid("少女がカメラを見る。", "zh"))

    def test_english_validation_rejects_cjk_scripts(self):
        self.assertTrue(
            is_output_language_valid("A girl slowly looks toward the camera.", "en")
        )
        self.assertFalse(is_output_language_valid("少女看向镜头。", "en"))
        self.assertFalse(is_output_language_valid("少女がカメラを見る。", "en"))

    def test_exact_quoted_source_text_is_allowed(self):
        source = '看板の文字「東京」を維持する'
        output = "少女走过写有「東京」的广告牌。"
        self.assertTrue(is_output_language_valid(output, "zh", source))

    def test_only_source_quoted_text_is_protected_and_restored(self):
        source = 'Keep the sign text "OPEN" unchanged.'
        enhanced = 'A storefront sign reads "OPEN" beside the entrance.'
        protected, placeholders = protect_source_quoted_literals(enhanced, source)
        self.assertIn("__PRESERVED_LITERAL_0__", protected)
        self.assertNotIn('"OPEN"', protected)
        self.assertEqual(
            restore_protected_literals(protected, placeholders),
            enhanced,
        )

    def test_correction_messages_preserve_enhanced_content(self):
        messages = build_language_correction_messages("少女が歩く。", "zh")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("添加、删除、概括或重新解释", messages[0]["content"])
        self.assertEqual(
            messages[1]["content"],
            "Enhanced Prompt:\n少女が歩く。",
        )

    def test_valid_output_skips_correction(self):
        calls = []

        def correction_callback(messages):
            calls.append(messages)
            return "不应调用"

        result, corrected = ensure_output_language(
            "少女看向镜头。",
            "zh",
            "",
            correction_callback,
        )
        self.assertEqual(result, "少女看向镜头。")
        self.assertFalse(corrected)
        self.assertEqual(calls, [])

    def test_mismatched_output_is_corrected_once(self):
        calls = []

        def correction_callback(messages):
            calls.append(messages)
            return "少女缓慢地看向镜头。"

        result, corrected = ensure_output_language(
            "少女がゆっくりカメラを見る。",
            "zh",
            "",
            correction_callback,
        )
        self.assertEqual(result, "少女缓慢地看向镜头。")
        self.assertTrue(corrected)
        self.assertEqual(len(calls), 1)

    def test_correction_output_drops_translated_enhanced_prompt_heading(self):
        result, corrected = ensure_output_language(
            "少女がゆっくりカメラを見る。",
            "zh",
            "",
            lambda messages: "增强提示词：\n少女缓慢地看向镜头。",
        )

        self.assertEqual(result, "少女缓慢地看向镜头。")
        self.assertTrue(corrected)

    def test_strip_echoed_prompt_heading_variants(self):
        cases = {
            "Enhanced Prompt:\nA girl fishing.": "A girl fishing.",
            "**Enhanced prompt:** A girl fishing.": "A girl fishing.",
            "增强后的提示词: 少女钓鱼。": "少女钓鱼。",
            "改写提示词：少女钓鱼。": "少女钓鱼。",
            "少女钓鱼。增强提示词：保持": "少女钓鱼。增强提示词：保持",
            "A sign reading Enhanced Prompt: hello": "A sign reading Enhanced Prompt: hello",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(strip_echoed_prompt_heading(text), expected)

    def test_invalid_correction_fails_instead_of_returning_wrong_language(self):
        with self.assertRaises(RuntimeError):
            ensure_output_language(
                "少女がカメラを見る。",
                "zh",
                "",
                lambda messages: "少女はまだカメラを見ている。",
            )


if __name__ == "__main__":
    unittest.main()

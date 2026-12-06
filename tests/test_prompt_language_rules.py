import unittest

from prompt_language_utils import (
    append_prompt_suffix,
    build_language_correction_messages,
    contains_han,
    contains_japanese,
    detect_input_language,
    ensure_output_language,
    is_output_language_valid,
    protect_source_quoted_literals,
)


class ScriptRangeTests(unittest.TestCase):
    def test_han_range_includes_both_ends(self):
        for char in ("一", "鿿"):
            with self.subTest(char=hex(ord(char))):
                self.assertTrue(contains_han(char))
        for char in ("䷿", "ꀀ"):
            with self.subTest(char=hex(ord(char))):
                self.assertFalse(contains_han(char))

    def test_kana_ranges_include_both_ends(self):
        # Hiragana, katakana and halfwidth katakana.
        for char in ("぀", "ゟ", "゠", "ヿ", "ｦ", "ｱ", "ﾟ"):
            with self.subTest(char=hex(ord(char))):
                self.assertTrue(contains_japanese(char))
                self.assertEqual(detect_input_language(f"abc{char}"), "ja")
        for char in ("〿", "㄀", "･", "ﾠ", "a"):
            with self.subTest(char=hex(ord(char))):
                self.assertFalse(contains_japanese(char))


class SuffixPunctuationTests(unittest.TestCase):
    def test_suffix_after_ascii_punctuation_is_separated_by_a_space(self):
        for mark in (",", ".", "!", "?", ";", ":"):
            with self.subTest(mark=mark):
                self.assertEqual(append_prompt_suffix(f"a{mark}", "b", "zh"), f"a{mark} b")

    def test_suffix_after_fullwidth_punctuation_is_joined_directly(self):
        for mark in ("，", "。", "！", "？", "；", "："):
            with self.subTest(mark=mark):
                self.assertEqual(append_prompt_suffix(f"甲{mark}", "乙", "en"), f"甲{mark}乙")


class OutputValidationTests(unittest.TestCase):
    def test_blank_output_is_not_valid(self):
        for language in ("en", "zh"):
            with self.subTest(language=language):
                self.assertFalse(is_output_language_valid("  ", language))

    def test_output_that_is_only_a_quoted_source_literal_is_not_english(self):
        self.assertFalse(is_output_language_valid('"中文"', "en", source_text='keep "中文"'))

    def test_english_output_needs_latin_letters_and_no_han(self):
        self.assertFalse(is_output_language_valid("123 !", "en"))
        self.assertFalse(is_output_language_valid("a cat 中文", "en"))
        self.assertTrue(is_output_language_valid("a cat, 123", "en"))

    def test_unsupported_language_is_rejected(self):
        with self.assertRaises(ValueError):
            is_output_language_valid("text", "ja")


class QuotedLiteralTests(unittest.TestCase):
    def test_literal_is_protected_even_when_a_longer_source_literal_is_absent(self):
        source = '"a very long quoted phrase" and "短"'

        protected, placeholders = protect_source_quoted_literals('text "短" here', source)

        self.assertEqual(protected, "text __PRESERVED_LITERAL_0__ here")
        self.assertEqual(placeholders, {"__PRESERVED_LITERAL_0__": '"短"'})


    def test_longer_source_literal_is_removed_before_a_literal_inside_it(self):
        # Removing 「文」 first would break the longer literal apart and leave Han text.
        source = '"中「文」中" and 「文」'

        self.assertTrue(is_output_language_valid('"中「文」中" ok', "en", source_text=source))


class CorrectionMessageTests(unittest.TestCase):
    def test_english_correction_asks_for_english_and_sends_the_prompt_as_user(self):
        messages = build_language_correction_messages("猫", "en")

        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("entirely to English", messages[0]["content"])
        self.assertIn("__PRESERVED_LITERAL_n__", messages[0]["content"])
        self.assertEqual(messages[1]["content"], "Enhanced Prompt:\n猫")

    def test_unsupported_correction_language_is_rejected(self):
        with self.assertRaises(ValueError):
            build_language_correction_messages("x", "ja")


class EnsureOutputLanguageTests(unittest.TestCase):
    def test_correction_that_drops_a_protected_literal_fails(self):
        source = 'sign says "東京"'

        with self.assertRaisesRegex(RuntimeError, "valid 'en' output"):
            ensure_output_language(
                '一个写着"東京"的标志',
                "en",
                source,
                lambda _messages: "a sign that says Tokyo",
            )

    def test_correction_that_keeps_the_protected_literal_is_restored(self):
        source = 'sign says "東京"'

        result = ensure_output_language(
            '一个写着"東京"的标志',
            "en",
            source,
            lambda _messages: "a sign that says __PRESERVED_LITERAL_0__",
        )

        self.assertEqual(result, ('a sign that says "東京"', True))


if __name__ == "__main__":
    unittest.main()

import sys
import types
import unittest
from unittest import mock

from api_retry_utils import (
    APIRequestError,
    api_error_from_response,
    call_with_retry,
    compute_retry_delay,
    is_processing_interrupt,
    is_retryable_api_error,
    normalize_max_attempts,
    throw_if_processing_interrupted,
    _interruptible_sleep,
)


def _named_error(name):
    return type(name, (Exception,), {})("transport failed")


class RetryClassificationTests(unittest.TestCase):
    def test_transient_status_codes_are_retried(self):
        for status in (408, 425, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                self.assertTrue(is_retryable_api_error(APIRequestError("op", status_code=status)))

    def test_other_status_codes_are_not_retried(self):
        for status in (None, 400, 401, 404, 409, 424, 426, 501, 505):
            with self.subTest(status=status):
                self.assertFalse(is_retryable_api_error(APIRequestError("op", status_code=status)))

    def test_transport_errors_named_like_timeouts_are_retried(self):
        names = (
            "ConnectTimeout",
            "ConnectionError",
            "ConnectionResetError",
            "ProtocolError",
            "ReadTimeout",
            "Timeout",
            "TimeoutError",
        )
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(is_retryable_api_error(_named_error(name)))

    def test_transport_error_found_through_cause_or_context(self):
        try:
            try:
                raise _named_error("ReadTimeout")
            except Exception as inner:
                raise ValueError("wrapped") from inner
        except ValueError as error:
            self.assertTrue(is_retryable_api_error(error))

        try:
            try:
                raise _named_error("ConnectTimeout")
            except Exception:
                raise ValueError("raised while handling")
        except ValueError as error:
            self.assertTrue(is_retryable_api_error(error))

    def test_error_chain_that_loops_back_is_not_retried(self):
        error = ValueError("loop")
        error.__cause__ = error

        self.assertFalse(is_retryable_api_error(error))

    def test_builtin_timeout_and_connection_errors_are_retried(self):
        self.assertTrue(is_retryable_api_error(TimeoutError()))
        self.assertTrue(is_retryable_api_error(ConnectionRefusedError()))


class APIRequestErrorTests(unittest.TestCase):
    def test_message_lists_only_the_details_given(self):
        self.assertEqual(str(APIRequestError("op")), "op failed")
        self.assertEqual(str(APIRequestError("op", status_code=0)), "op failed (status=0)")
        self.assertEqual(
            str(APIRequestError("op", status_code=429, code="Throttled", request_id="r1")),
            "op failed (status=429, code=Throttled, request_id=r1)",
        )

    def test_error_keeps_operation_and_request_id(self):
        error = APIRequestError("op", request_id="r1")

        self.assertEqual(error.operation, "op")
        self.assertEqual(error.request_id, "r1")

    def test_response_text_fields_are_stripped_and_blank_ones_dropped(self):
        response = {"status_code": "503", "code": "  ", "message": " busy ", "request_id": None}

        error = api_error_from_response(response, "op")

        self.assertEqual(error.status_code, 503)
        self.assertIsNone(error.code)
        self.assertEqual(error.service_message, "busy")
        self.assertIsNone(error.request_id)
        self.assertEqual(str(error), "op failed (status=503)")

    def test_unreadable_status_is_none(self):
        self.assertIsNone(api_error_from_response({"status_code": "bad"}, "op").status_code)

    def test_negative_retry_after_becomes_zero(self):
        self.assertEqual(api_error_from_response({"retry_after": "-3"}, "op").retry_after, 0.0)

    def test_infinite_retry_after_falls_back_to_header(self):
        response = {"retry_after": "inf", "headers": {"Retry-After": "6"}}

        self.assertEqual(api_error_from_response(response, "op").retry_after, 6.0)


class HeaderObject:
    """Headers that are not a Mapping but have get(), like some HTTP clients."""

    def __init__(self, values, raise_for=()):
        self.values = values
        self.raise_for = raise_for
        self.asked = []

    def get(self, key):
        self.asked.append(key)
        if key in self.raise_for:
            raise KeyError(key)
        return self.values.get(key)


class HeaderReadingTests(unittest.TestCase):
    def _retry_after(self, headers):
        return api_error_from_response({"headers": headers}, "op").retry_after

    def test_header_object_is_read_by_exact_name_first(self):
        headers = HeaderObject({"Retry-After": "2", "retry-after": "9"})

        self.assertEqual(self._retry_after(headers), 2.0)
        self.assertEqual(headers.asked, ["Retry-After"])

    def test_header_object_falls_back_to_lowercase_name(self):
        for raise_for in ((), ("Retry-After",)):
            with self.subTest(raise_for=raise_for):
                headers = HeaderObject({"retry-after": "7"}, raise_for=raise_for)

                self.assertEqual(self._retry_after(headers), 7.0)
                self.assertEqual(headers.asked, ["Retry-After", "retry-after"])

    def test_headers_without_the_value_give_no_retry_after(self):
        for headers in (None, object(), {}, {"Other": "1"}, HeaderObject({})):
            with self.subTest(headers=headers):
                self.assertIsNone(self._retry_after(headers))


class AttemptCountTests(unittest.TestCase):
    def test_attempt_count_is_read_as_an_integer(self):
        self.assertEqual(normalize_max_attempts("3", lambda _message: None), 3)

    def test_attempt_count_within_limit_is_kept_without_a_message(self):
        messages = []

        self.assertEqual(normalize_max_attempts(1, messages.append), 1)
        self.assertEqual(normalize_max_attempts(10, messages.append), 10)
        self.assertEqual(messages, [])

    def test_attempt_count_above_limit_is_capped(self):
        messages = []

        self.assertEqual(normalize_max_attempts(11, messages.append), 10)
        self.assertEqual(len(messages), 1)

    def test_invalid_attempt_count_is_rejected(self):
        for value, message in (("x", "must be an integer"), (None, "must be an integer"), (0, "at least 1")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    normalize_max_attempts(value, lambda _message: None)


class RetryDelayTests(unittest.TestCase):
    def test_backoff_doubles_from_one_second(self):
        for failed_attempt, delay in ((0, 1.0), (1, 1.0), (2, 2.0), (3, 4.0), (5, 16.0)):
            with self.subTest(failed_attempt=failed_attempt):
                self.assertEqual(compute_retry_delay(failed_attempt, random_fn=lambda: 0.0), delay)

    def test_jitter_adds_up_to_a_quarter_of_the_backoff(self):
        for random_value, delay in ((1.0, 5.0), (0.5, 4.5), (2.0, 5.0), (-1.0, 4.0)):
            with self.subTest(random_value=random_value):
                self.assertEqual(compute_retry_delay(3, random_fn=lambda: random_value), delay)

    def test_delay_is_capped_at_max_delay(self):
        self.assertEqual(compute_retry_delay(6, random_fn=lambda: 1.0), 30.0)
        self.assertEqual(compute_retry_delay(5, random_fn=lambda: 1.0), 20.0)
        self.assertEqual(compute_retry_delay(3, random_fn=lambda: 1.0, max_delay=4.5), 4.5)

    def test_retry_after_is_used_within_zero_and_max_delay(self):
        for retry_after, delay in ((7.5, 7.5), (-2.0, 0.0), (100.0, 30.0), (0.0, 0.0)):
            with self.subTest(retry_after=retry_after):
                self.assertEqual(compute_retry_delay(1, retry_after=retry_after, random_fn=lambda: 1.0), delay)


class InterruptibleSleepTests(unittest.TestCase):
    def _sleep(self, delay):
        sleeps, checks = [], []
        _interruptible_sleep(delay, sleeps.append, lambda: checks.append(True))
        return sleeps, len(checks)

    def test_sleep_is_split_into_quarter_seconds_with_a_check_before_each(self):
        sleeps, checks = self._sleep(0.6)

        self.assertEqual([round(s, 6) for s in sleeps], [0.25, 0.25, 0.1])
        self.assertEqual(checks, 4)

    def test_no_delay_only_checks_once(self):
        for delay in (0.0, -1.0):
            with self.subTest(delay=delay):
                self.assertEqual(self._sleep(delay), ([], 1))


class CallWithRetryTests(unittest.TestCase):
    def _failing_then(self, error, failures):
        calls = []

        def operation():
            calls.append(True)
            if len(calls) <= failures:
                raise error
            return "ok"

        return operation, calls

    def test_attempt_cap_message_goes_to_the_given_logger(self):
        messages = []
        operation, _calls = self._failing_then(None, 0)

        call_with_retry(
            operation,
            max_attempts=20,
            operation_name="op",
            interrupt_check=lambda: None,
            interrupt_error_check=lambda _error: False,
            logger=messages.append,
        )

        self.assertEqual(len(messages), 1)
        self.assertIn("capping at 10", messages[0])

    def test_retry_message_numbers_the_next_attempt(self):
        messages = []
        operation, calls = self._failing_then(APIRequestError("op", status_code=503), 2)

        result = call_with_retry(
            operation,
            max_attempts=3,
            operation_name="op",
            sleep_fn=lambda _s: None,
            random_fn=lambda: 0.0,
            interrupt_check=lambda: None,
            interrupt_error_check=lambda _error: False,
            logger=messages.append,
        )

        self.assertEqual(result, "ok")
        self.assertEqual(len(calls), 3)
        self.assertIn("APIRequestError", messages[0])
        self.assertIn("attempt 2/3 in 1.00s", messages[0])
        self.assertIn("attempt 3/3 in 2.00s", messages[1])

    def test_single_attempt_does_not_retry(self):
        operation, calls = self._failing_then(TimeoutError(), 1)

        with self.assertRaises(TimeoutError):
            call_with_retry(
                operation,
                max_attempts=1,
                operation_name="op",
                interrupt_check=lambda: None,
                interrupt_error_check=lambda _error: False,
                logger=lambda _message: None,
            )

        self.assertEqual(len(calls), 1)

    def test_interrupt_error_is_raised_without_retrying(self):
        operation, calls = self._failing_then(TimeoutError(), 1)

        with self.assertRaises(TimeoutError):
            call_with_retry(
                operation,
                max_attempts=3,
                operation_name="op",
                sleep_fn=lambda _s: None,
                interrupt_check=lambda: None,
                interrupt_error_check=lambda _error: True,
                logger=lambda _message: None,
            )

        self.assertEqual(len(calls), 1)


class InterruptProcessingException(Exception):
    pass


class ComfyInterruptTests(unittest.TestCase):
    def _comfy_modules(self, throw=None):
        model_management = types.ModuleType("comfy.model_management")
        model_management.InterruptProcessingException = InterruptProcessingException
        model_management.throw_exception_if_processing_interrupted = throw or (lambda: None)
        comfy = types.ModuleType("comfy")
        comfy.model_management = model_management
        return {"comfy": comfy, "comfy.model_management": model_management}

    def test_comfy_interrupt_exception_is_recognized(self):
        with mock.patch.dict(sys.modules, self._comfy_modules()):
            self.assertTrue(is_processing_interrupt(InterruptProcessingException()))
            self.assertFalse(is_processing_interrupt(TimeoutError()))

    def test_interrupt_is_not_recognized_without_comfy(self):
        with mock.patch.dict(sys.modules, {"comfy": None, "comfy.model_management": None}):
            self.assertFalse(is_processing_interrupt(InterruptProcessingException()))
            throw_if_processing_interrupted()

    def test_comfy_interrupt_check_raises_when_processing_was_cancelled(self):
        def throw():
            raise InterruptProcessingException()

        with mock.patch.dict(sys.modules, self._comfy_modules(throw)):
            with self.assertRaises(InterruptProcessingException):
                throw_if_processing_interrupted()


if __name__ == "__main__":
    unittest.main()

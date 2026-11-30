from unittest.mock import Mock

import httpx
import pytest

from src import transcriber


@pytest.mark.parametrize(
    "error_type", [httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.ConnectError]
)
def test_polling_recovers_on_same_transcript(monkeypatch, error_type):
    transcript = Mock(id="existing-job")
    transcript.wait_for_completion.side_effect = [
        error_type("connection lost"),
        transcript,
    ]
    sleep = Mock()
    monkeypatch.setattr(transcriber.time, "sleep", sleep)

    assert transcriber._wait_for_transcript(transcript) is transcript
    assert transcript.wait_for_completion.call_count == 2
    sleep.assert_called_once_with(2)


def test_polling_stops_after_bounded_retries_and_keeps_job_id(monkeypatch):
    transcript = Mock(id="existing-job")
    transcript.wait_for_completion.side_effect = httpx.RemoteProtocolError("lost")
    sleep = Mock()
    monkeypatch.setattr(transcriber.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="existing-job") as failure:
        transcriber._wait_for_transcript(transcript)

    assert isinstance(failure.value.__cause__, httpx.RemoteProtocolError)
    assert transcript.wait_for_completion.call_count == 4
    assert [call.args[0] for call in sleep.call_args_list] == [2, 4, 8]


def test_polling_does_not_retry_application_errors(monkeypatch):
    transcript = Mock(id="existing-job")
    transcript.wait_for_completion.side_effect = ValueError("invalid response")
    sleep = Mock()
    monkeypatch.setattr(transcriber.time, "sleep", sleep)

    with pytest.raises(ValueError, match="invalid response"):
        transcriber._wait_for_transcript(transcript)

    assert transcript.wait_for_completion.call_count == 1
    sleep.assert_not_called()

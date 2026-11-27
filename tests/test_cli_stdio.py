import io

from kronos_analyzer.cli import ensure_utf8_stdio


class _Stream(io.TextIOWrapper):
    def __init__(self, encoding: str, tty: bool):
        super().__init__(io.BytesIO(), encoding=encoding)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_redirected_cp1252_stream_is_switched_to_utf8():
    stream = _Stream("cp1252", tty=False)
    ensure_utf8_stdio([stream])
    stream.write("ホシノ")
    stream.flush()
    assert stream.buffer.getvalue().decode("utf-8") == "ホシノ"


def test_interactive_console_is_left_alone():
    stream = _Stream("cp1252", tty=True)
    ensure_utf8_stdio([stream])
    assert stream.encoding == "cp1252"

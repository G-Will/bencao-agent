"""CLI 加载动画:用户回车后显示 spinner,流式首个 token 到达时停止.

设计:
- 独立后台线程,主线程可以专心 stream LLM
- 退格符覆盖整行(同列刷新)
- 不可用 TTY(管道、重定向)时自动降级为「Thinking...」静默文字
- 提供 context manager 接口
"""

from __future__ import annotations

import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator


_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class Spinner:
    """简单的回退覆盖 spinner.

    Usage:
        s = Spinner("正在检索知识库")
        s.start()
        try:
            ... do work ...
        finally:
            s.stop()
    """

    def __init__(
        self,
        text: str = "思考中",
        stream=sys.stderr,
        delay: float = 0.08,
    ) -> None:
        self.text = text
        self.stream = stream
        self.delay = delay
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_tty = hasattr(stream, "isatty") and stream.isatty()
        self._started_at: float | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._started_at = time.time()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        i = 0
        while not self._stop.is_set():
            frame = _FRAMES[i % len(_FRAMES)]
            # 只显示 spinner 动画字符,不附带文字/时间
            line = f"\r{frame}"
            if self._is_tty:
                self.stream.write(line)
                self.stream.flush()
            else:
                # 非 TTY:第一帧写一次,之后不重绘
                if i == 0:
                    self.stream.write(line)
                    self.stream.flush()
            i += 1
            self._stop.wait(self.delay)
        # 清掉 spinner 字符(回车 + 空格覆盖 + 回车),并换到新行
        if self._is_tty:
            # 用一个等宽字符覆盖(中文按 2 列宽算)+ 回到行首
            self.stream.write("\r \r\n")
            self.stream.flush()

    def update(self, text: str) -> None:
        """动态更新提示文字."""
        self.text = text

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._thread = None


@contextmanager
def loading(text: str = "思考中") -> Iterator[Spinner]:
    """context manager 风格的 loading."""
    s = Spinner(text)
    s.start()
    try:
        yield s
    finally:
        s.stop()

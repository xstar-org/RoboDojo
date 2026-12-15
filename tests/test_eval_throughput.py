"""CPU-only checks for log capture and video writes."""
import io
import os
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.eval_client.physx_warning_monitor import PhysXWarningMonitor
from utils.save_file import VideoStreamWriter


class ThroughputTests(unittest.TestCase):
    def test_small_pipe_and_socket_fallback(self):
        monitor = PhysXWarningMonitor()
        for denied in (False, True):
            with patch.object(monitor, "_enlarge_pipe"), patch("fcntl.fcntl", return_value=8192), \
                    patch("socket.socketpair", side_effect=OSError if denied else socket.socketpair):
                r, w = monitor._capture_stream()
            try:
                payload = b"warning\n" if denied else b"x" * 32768
                os.set_blocking(w, False)
                self.assertEqual(os.write(w, payload), len(payload))
                self.assertEqual(os.read(r, len(payload)), payload)
            finally:
                os.close(w)
                os.close(r)

    def test_video_bytes(self):
        for channels in (3, 4):
            frame = np.arange(4*6*channels, dtype=np.uint8).reshape(4, 6, channels)
            buf = io.BytesIO()
            writer = VideoStreamWriter.__new__(VideoStreamWriter)
            writer.proc = SimpleNamespace(stdin=buf)
            writer.height, writer.width, writer.channels = frame.shape
            writer.n_frames = 0
            writer.append(frame)
            writer.append(frame[:, ::-1])
            self.assertEqual(buf.getvalue(), frame.tobytes() + frame[:, ::-1].tobytes())
            self.assertEqual(writer.n_frames, 2)

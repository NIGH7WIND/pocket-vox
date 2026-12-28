import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import sounddevice as sd

from pocket_vox.audio import Pause, PlaybackProgress, play_response
from pocket_vox.config import LLMConfig, TTSConfig
from pocket_vox.pacing import pace
from pocket_vox.providers import LLMClient


class TestPacing(unittest.TestCase):
    def test_boundary_counts_existing_silence(self):
        audio = np.r_[np.zeros(30), np.ones(400), np.zeros(80)]
        for text, expected in [('He said "yes."', 300), ('Wait,', 110), ('no mark', 0)]:
            result, head, remaining = pace(text, audio, 1000, TTSConfig(), timed=False)
            self.assertIs(result, audio)
            self.assertEqual((head, remaining), (30, expected))

    def test_internal_gap_only_grows_at_punctuation(self):
        audio = np.r_[np.ones(500), np.zeros(100), np.ones(500)]
        for text, timed, added in [
            ("First, relax.", False, 90), ("First. Relax.", False, 280),
            ("First, relax.", True, 0), ("About 3.14 here", False, 0),
            ("First relax.", False, 0),
        ]:
            result, _, _ = pace(text, audio, 1000, TTSConfig(), timed=timed)
            self.assertEqual(len(result), len(audio) + added)
            np.testing.assert_array_equal(result[result != 0], audio[audio != 0])
        self.assertIs(pace("First, relax.", audio, 1000, TTSConfig(clause_pause_ms=0),
                           timed=False)[0], audio)

    @patch("pocket_vox.audio._output_latency", return_value="low")
    @patch("pocket_vox.audio.sd.OutputStream")
    def test_pause_is_not_speech_or_history(self, output, latency):
        progress = PlaybackProgress("question")
        progress.chunks.extend(["First.", "Next."])
        q = queue.Queue()
        q.put((np.ones(2), 1000))
        q.put(Pause(5))
        q.put((np.ones(2), 1000))
        q.put(None)
        blocks = np.empty((3, 4, 1))
        timing = SimpleNamespace(outputBufferDacTime=0, currentTime=0)

        def start():
            args = output.call_args.kwargs
            with self.assertRaises(sd.CallbackStop):
                for block in blocks:
                    args["callback"](block, 4, timing, None)
            args["finished_callback"]()

        output.return_value.start.side_effect = start
        with patch("pocket_vox.audio.time.perf_counter", side_effect=[1, 1.004, 1.008]):
            play_response(q, threading.Event(), Mock(), progress=progress)
        np.testing.assert_array_equal(blocks.ravel(), [1,1,0,0,0,0,0,1,1,0,0,0])
        self.assertEqual(progress.interrupted_log(1.005), "Bot: First. [Interrupted]")
        self.assertAlmostEqual(progress.starts[1] - progress.ends[0], .005)

    def test_spoken_cues_respect_overrides_and_explicit_requests(self):
        client = LLMClient(LLMConfig(), None)
        cue = "Can you slow down a bit and take me step by step"
        self.assertIn("ONE question", client._messages([], cue)[-1]["content"])
        self.assertIn("No hints", client._spoken_request("Are you familiar with this DSA problem?"))
        for text in ("Why does the computer slow down?", "Walk me through every step",
                     "Explain the full solution step by step", "Can you solve this problem?"):
            self.assertEqual(client._spoken_request(text), text)
        custom = LLMClient(LLMConfig(system_prompt="Custom"), None)
        self.assertEqual(custom._spoken_request(cue), cue)

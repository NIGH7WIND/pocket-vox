"""Turn behavior without a microphone, GPU, network or keyboard hook."""

import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import sounddevice as sd
from pynput import keyboard

from pocket_vox.audio import AudioMeter, AudioRecorder, PlaybackProgress, _output_latency, play_response
from pocket_vox.config import AppConfig
from pocket_vox.controller import VoiceDoubtAssistant
from pocket_vox.pipeline import respond_pipelined


class TurnTests(unittest.TestCase):
    @patch("pocket_vox.audio.sys.platform", "win32")
    @patch("pocket_vox.audio.sd.query_hostapis")
    @patch("pocket_vox.audio.sd.query_devices")
    def test_mme_latency_preserves_faster_buffers_and_other_drivers(self, devices, hosts):
        hosts.return_value = {"name": "MME"}
        devices.return_value = {"hostapi": 0, "default_low_output_latency": 0.09}
        self.assertEqual(_output_latency(), 0.03)
        devices.return_value["default_low_output_latency"] = 0.01
        self.assertEqual(_output_latency(), 0.01)
        hosts.return_value = {"name": "Windows WASAPI"}
        self.assertEqual(_output_latency(), "low")

    def test_meter_normalizes_pcm_and_float_and_ignores_other_modes(self):
        meter = AudioMeter()
        self.assertEqual(meter.level("REC"), 0)
        meter.mic = np.full(512, -2048, dtype=np.int16).tobytes()
        meter.output = np.full(512, 0.0625, dtype=np.float32)
        self.assertGreater(meter.level("REC"), 0)
        self.assertAlmostEqual(meter.level("REC"), meter.level("SPEAKING"))
        self.assertEqual(meter.level("ASR"), 0)
        meter.mic = np.full(512, -32768, dtype=np.int16).tobytes()
        self.assertEqual(meter.level("REC"), 1)


    @patch("pocket_vox.audio.sd.InputStream")
    def test_pcm_streamed_and_count_reset(self, stream):
        recorder = AudioRecorder(16000, 1)
        sent = []
        pcm = np.array([[1], [2]], dtype=np.int16)
        recorder.start(sent.append)
        callback = stream.call_args.kwargs["callback"]
        callback(pcm, 2, None, None)
        callback(pcm, 2, None, None)
        self.assertEqual(recorder.stop(), 4)
        self.assertEqual(sent, [pcm.tobytes()] * 2)
        self.assertEqual(recorder.stop(), 0)

    @patch("pocket_vox.controller.pyperclip.paste", return_value="context")
    def test_clipboard_is_opt_in_and_repeat_is_ignored(self, paste):
        cfg = AppConfig()
        cfg.audio.beep_enabled = False
        assistant = VoiceDoubtAssistant(cfg, Mock(), Mock(), Mock(), queue.Queue())
        assistant.recorder = Mock()
        key = assistant.toggle_key
        assistant.on_press(key)
        assistant.on_press(key)
        assistant.recorder.stop.assert_not_called()
        self.assertEqual(assistant._build_question("hi", assistant._with_clipboard), "hi")
        paste.assert_not_called()
        assistant.on_release(key)
        with patch("pocket_vox.controller.threading.Thread") as worker:
            assistant.on_press(key)
            self.assertFalse(worker.call_args.kwargs["args"][-1])
            assistant.busy = False
            assistant.on_release(key)
            assistant.on_press(keyboard.Key.shift_l)
            assistant.on_press(key)
            self.assertEqual(list(assistant.ui_queue.queue)[-1], ("MODE", "REC_CLIPBOARD"))
            assistant.on_release(keyboard.Key.shift_l)
            assistant.on_release(key)
            assistant.on_press(key)
            enabled = worker.call_args.kwargs["args"][-1]
            self.assertTrue(enabled)
            self.assertIn("context", assistant._build_question("hi", enabled))

    @patch("pocket_vox.audio.sd.OutputStream")
    def test_one_stream_contiguous_chunks_and_dac_estimate(self, output):
        q = queue.Queue()
        for values in ([1, 2], [3, 4, 5]):
            q.put((np.array(values, dtype=np.float32), 24000))
        q.put(None)
        blocks = []
        timing = SimpleNamespace(outputBufferDacTime=10.25, currentTime=10)
        def start():
            kwargs = output.call_args.kwargs
            try:
                for _ in range(2):
                    block = np.empty((3, 1))
                    blocks.append(block)
                    kwargs["callback"](block, 3, timing, None)
            except sd.CallbackStop:
                kwargs["finished_callback"]()
            else:
                self.fail("output did not drain")
        output.return_value.start.side_effect = start
        notify = Mock()
        progress = PlaybackProgress("question")
        progress.chunks.extend(["First.", "Second.", "Queued."])
        with patch("pocket_vox.audio.time.perf_counter", side_effect=[2, 2 + 3/24000]):
            play_response(q, threading.Event(), notify, progress=progress, rate=24000)
        self.assertEqual(progress.interrupted_turn(2.24)[1], "[Interrupted]")
        self.assertEqual(progress.interrupted_log(2.24), "Bot: [Interrupted]")
        self.assertEqual(progress.interrupted_log(2.25 + 4/24000),
                         "Bot: First. [Interrupted]\n[Cut-off phrase, full text] Second.")
        self.assertEqual(progress.interrupted_turn(2.25 + 3/24000)[1], "First. [Interrupted]")
        self.assertEqual(progress.interrupted_turn(3)[1], "First. Second. [Interrupted]")
        notify.assert_called_once_with(2.25)
        output.assert_called_once()
        output.return_value.close.assert_called_once()
        np.testing.assert_array_equal(np.vstack(blocks).ravel(), [1, 2, 3, 4, 5, 0])

    @patch("pocket_vox.audio.sd.OutputStream")
    def test_reopen_if_warmup_rate_differs(self, output):
        q = queue.Queue()
        q.put((np.ones(5), 24000))
        speculative, actual = Mock(), Mock()
        output.side_effect = [speculative, actual]
        actual.start.side_effect = lambda: output.call_args.kwargs["finished_callback"]()
        play_response(q, threading.Event(), self.fail, rate=16000)
        self.assertEqual([call.kwargs["samplerate"] for call in output.call_args_list],
                         [16000, 24000])
        speculative.start.assert_not_called()
        speculative.close.assert_called_once()
        actual.close.assert_called_once()

    @patch("pocket_vox.audio.sd.OutputStream")
    def test_preopened_stream_closes_without_start_on_empty_response(self, output):
        q = Mock()
        def empty():
            output.assert_called_once()
            return None
        q.get.side_effect = empty
        play_response(q, threading.Event(), self.fail, rate=24000)
        output.return_value.start.assert_not_called()
        output.return_value.close.assert_called_once()

    @patch("pocket_vox.audio.sd.OutputStream")
    def test_cancel_aborts_active_stream(self, output):
        q = queue.Queue()
        q.put((np.ones(10), 24000))
        cancel = threading.Event()
        def start():
            kwargs = output.call_args.kwargs
            cancel.set()
            with self.assertRaises(sd.CallbackAbort):
                kwargs["callback"](np.empty((3, 1)), 3, None, None)
            kwargs["finished_callback"]()
        output.return_value.start.side_effect = start
        play_response(q, cancel, self.fail)
        output.return_value.close.assert_called_once()

    @patch("pocket_vox.pipeline.play_response")
    @patch("pocket_vox.pipeline.time")
    def test_llm_total_excludes_playback(self, clock, play):
        clock.perf_counter.return_value = 1.0
        def tokens(*args):
            clock.perf_counter.return_value = 1.25
            yield "Hello"
            clock.perf_counter.return_value = 1.5
        def playback(q, cancel, notify, meter, progress, rate):
            q.get(timeout=1)
            notify(2.0)
            q.get(timeout=1)
            clock.perf_counter.return_value = 7.0
        play.side_effect = playback
        llm = Mock()
        llm.stream_chat.side_effect = tokens
        tts = Mock()
        tts.synthesize.return_value = (np.ones(5), 24000)
        result = respond_pipelined(tts, llm, [], "hi", 0.5, threading.Event())
        tts.synthesize.assert_called_once_with("Hello")
        self.assertEqual(result.llm_ttft_ms, 250)
        self.assertEqual(result.llm_total_ms, 500)
        self.assertEqual(result.playback_start_ms, 1500)
        self.assertEqual(result.submit_to_llm_ms, 500)
        self.assertEqual(result.dac_delay_ms, 500)
        self.assertEqual(result.output_start_ms, 0)
        self.assertEqual(result.tts_wait_ms, 0)

    @patch("pocket_vox.pipeline.print")
    @patch("pocket_vox.pipeline.time")
    @patch("pocket_vox.pipeline.play_response")
    def test_first_tts_log_excludes_later_chunks_and_padding(self, play, clock, output):
        clock.perf_counter.return_value = 1.0
        def synthesize(text):
            clock.perf_counter.return_value += 0.25
            return np.ones(48000), 24000
        llm, tts = Mock(), Mock()
        llm.stream_chat.return_value = ["Hi. ", "How are you? ", "Second."]
        tts.synthesize.side_effect = synthesize
        result = respond_pipelined(tts, llm, [], "hi", 0, threading.Event(), end_pad_ms=180)
        self.assertEqual(result.chunks, 2)
        output.assert_called_once_with(
            "[tts] Chunk 1: 16 chars | 4 words | Audio=2000ms | Synth=250ms | RTF=0.125"
        )

    @patch("pocket_vox.pipeline.play_response")
    def test_padding_once_after_last_chunk(self, play):
        audio = []
        def drain(q, cancel, notify, meter, progress, rate):
            while (item := q.get(timeout=1)) is not None:
                audio.append(item[0])
        play.side_effect = drain
        llm, tts = Mock(), Mock()
        llm.stream_chat.return_value = ["This is chunk one. ", "Second."]
        tts.synthesize.return_value = (np.ones(3), 24000)
        result = respond_pipelined(tts, llm, [], "hi", 0, threading.Event(), end_pad_ms=180)
        self.assertEqual(result.chunks, 2)
        self.assertEqual([len(x) for x in audio], [3, 3, 4320])
        self.assertFalse(audio[-1].any())

    def assistant(self):
        cfg = AppConfig()
        cfg.audio.beep_enabled = False
        a = VoiceDoubtAssistant(cfg, Mock(), Mock(), Mock(), queue.Queue())
        a.recorder = Mock()
        a.busy = True
        a.asr_session = Mock()
        a.asr_session.finish.return_value = ("old question", 1)
        return a

    @patch("pocket_vox.controller.threading.Thread")
    def test_submit_after_missed_release(self, thread):
        a = self.assistant()
        a.busy = False
        a.on_press(a.toggle_key)
        a._check_release(20, lambda vk: 0x8001)
        a.on_press(a.toggle_key)
        a.recorder.stop.assert_not_called()
        a._check_release(20, lambda vk: 1)
        a.on_press(a.toggle_key)
        a.recorder.stop.assert_called_once()
        thread.return_value.start.assert_called_once()
        self.assertFalse(a.recording)
        self.assertTrue(a.busy)

    @patch("pocket_vox.controller.respond_pipelined")
    @patch("builtins.print")
    def test_interrupt_speech_starts_recording_in_one_press(self, output, pipeline):
        a = self.assistant()
        old = a.cancel_event
        def interrupt(**kwargs):
            progress = kwargs["progress"]
            progress.chunks.extend(["First.", "Second.", "Queued."])
            progress.starts.extend([0, 0])
            progress.ends.append(0)
            kwargs["on_speaking"]()
            a.on_press(a.toggle_key)
            a.on_release(a.toggle_key)
            return None
        pipeline.side_effect = interrupt
        a._process_turn(16000, a.asr_session, old, 0, False)
        self.assertTrue(old.is_set())
        self.assertFalse(a.cancel_event.is_set())
        self.assertTrue(a.recording)
        a.recorder.start.assert_called_once()
        self.assertEqual(list(a.history), [("old question", "First. [Interrupted]")])
        self.assertEqual(output.call_args_list, [
            call("You: old question"),
            call("Bot: First. [Interrupted]\n[Cut-off phrase, full text] Second."),
        ])
        self.assertEqual(list(a.ui_queue.queue)[-1], ("MODE", "REC"))

    @patch("pocket_vox.controller.respond_pipelined")
    def test_late_turn_cannot_publish_after_new_recording(self, pipeline):
        a = self.assistant()
        def late(**kwargs):
            for _ in range(2):
                a.on_press(a.toggle_key)
                a.on_release(a.toggle_key)
            self.assertTrue(a.recording)
            kwargs["on_speaking"]()
            return Mock(answer="obsolete")
        pipeline.side_effect = late
        a._process_turn(16000, a.asr_session, a.cancel_event, 0, False)
        self.assertEqual(list(a.history), [("old question", "[Interrupted]")])
        self.assertIs(a.asr_session, a.asr.start_session.return_value)
        self.assertEqual(list(a.ui_queue.queue)[-1], ("MODE", "REC"))

    def test_asr_silence_before_commit(self):
        for ms, size in [(250, 8000), (100, 3200), (0, 0)]:
            with self.subTest(ms=ms):
                a = self.assistant()
                a.config.asr.end_pad_ms = ms
                session = a.asr_session
                session.finish.return_value = ("", 1)
                session.send_audio(b"\x01\x02")
                a._process_turn(16000, session, a.cancel_event, 0, False)
                expected = [call.send_audio(b"\x01\x02")]
                if size:
                    expected.append(call.send_audio(bytes(size)))
                self.assertEqual(session.method_calls, expected + [call.finish()])

    def test_submit_primes_existing_history_before_asr_finishes(self):
        a = self.assistant()
        a.history.append(("question", "answer"))
        def finish():
            a.llm.prime_history.assert_called_once_with((("question", "answer"),))
            return "", 1
        a.asr_session.finish.side_effect = finish
        a._process_turn(16000, a.asr_session, a.cancel_event, 0, False)
        a.llm.prime_history.assert_called_once()

    def test_too_short_recording_does_not_prime(self):
        a = self.assistant()
        a._process_turn(1, a.asr_session, a.cancel_event, 0, False)
        a.llm.prime_history.assert_not_called()

    def test_error_is_not_immediately_hidden(self):
        a = self.assistant()
        a.asr_session.finish.side_effect = TimeoutError()
        a._process_turn(16000, a.asr_session, a.cancel_event, 0, False)
        self.assertFalse(a.busy)
        self.assertEqual(list(a.ui_queue.queue), [("MODE", "ERROR"), ("STATUS", "ASR failed")])

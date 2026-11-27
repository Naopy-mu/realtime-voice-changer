"""Timing alignment, bounded queues, reset and fail-closed enhancement tests."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from noise_suppression import EnhancedEngine, FRAME, RNNoise, StreamingNoiseSuppressor, TrebleSoftener


class OneFrameDelay:
    """RNNoise's overlap delay, with a transparent unity mask."""
    def __init__(self):
        self.reset()
        self.closed = False

    def reset(self):
        self.previous = np.zeros(FRAME, np.float32)

    def process(self, frame):
        previous, self.previous = self.previous, frame.copy()
        return previous

    def close(self):
        self.closed = True


class AdapterTests(unittest.TestCase):
    def test_non_divisible_512_hop_and_448_overlap_keep_exact_20ms_alignment(self):
        class WindowDelay(OneFrameDelay):
            frame_size = 512
            delay_samples = 448

            def reset(self):
                self.previous = np.zeros(448, np.float32)

            def process(self, frame):
                joined = np.concatenate((self.previous, frame))
                self.previous = joined[512:].copy()
                return joined[:512]

        filter = StreamingNoiseSuppressor('balanced', WindowDelay())
        source = np.random.default_rng(5).normal(0, .03, 624*100).astype(np.float32)
        outputs = []
        for start in range(0, len(source), 624):
            outputs.append(filter.process(source[start:start+624]))
            self.assertLess(len(filter.pending), 512)
            self.assertLessEqual(len(filter.ready), 512)
        expected = np.concatenate((np.zeros(960, np.float32), source))[:len(source)]
        np.testing.assert_allclose(np.concatenate(outputs), expected, atol=2e-8)
        self.assertEqual(filter.delay_ms, 20.)

    def test_wet_and_dry_are_aligned_for_every_native_converter_block_size(self):
        for size in (624, 1248, 2496):
            for mode in ('balanced', 'strong'):
                with self.subTest(size=size, mode=mode):
                    filter = StreamingNoiseSuppressor(mode, OneFrameDelay())
                    rng = np.random.default_rng(3)
                    source = rng.normal(0, .05, size*40).astype(np.float32)
                    result = []
                    for start in range(0, len(source), size):
                        before = source[start:start+size].copy()
                        converted = filter.process(source[start:start+size])
                        np.testing.assert_array_equal(source[start:start+size], before)
                        self.assertEqual(converted.shape, (size,))
                        self.assertLess(len(filter.pending), FRAME)
                        self.assertLessEqual(len(filter.ready), FRAME)
                        self.assertEqual(len(filter.dry), 960)
                        result.append(converted)
                    expected = np.concatenate((np.zeros(960, np.float32), source))[:len(source)]
                    np.testing.assert_allclose(np.concatenate(result), expected, atol=2e-8)
                    filter.close()

    def test_arbitrary_small_blocks_do_not_underflow_or_accumulate_latency(self):
        filter = StreamingNoiseSuppressor('balanced', OneFrameDelay())
        sizes = [1, 47, 480, 624, 300, 1248, 19, 500, 960]*10
        source = np.linspace(-.1, .1, sum(sizes), dtype=np.float32)
        result, position = [], 0
        for size in sizes:
            result.append(filter.process(source[position:position+size]))
            position += size
            self.assertLess(len(filter.pending), FRAME)
            self.assertLessEqual(len(filter.ready), FRAME)
        expected = np.concatenate((np.zeros(960, np.float32), source))[:len(source)]
        np.testing.assert_allclose(np.concatenate(result), expected, atol=2e-8)

    def test_reset_removes_old_voice_and_closing_prevents_further_audio(self):
        filter = StreamingNoiseSuppressor('strong', OneFrameDelay())
        filter.process(np.full(624, .1, np.float32))
        filter.reset()
        for _ in range(5):
            np.testing.assert_array_equal(filter.process(np.zeros(624, np.float32)), np.zeros(624))
        filter.close()
        self.assertTrue(filter.denoiser.closed)
        with self.assertRaises(RuntimeError):
            filter.process(np.zeros(624, np.float32))

    def test_failure_does_not_return_unfiltered_or_microphone_audio(self):
        bad = OneFrameDelay()
        bad.process = lambda frame: np.full(FRAME, np.nan, np.float32)
        filter = StreamingNoiseSuppressor('balanced', bad)
        with self.assertRaises(RuntimeError):
            filter.process(np.ones(624, np.float32))

    def test_wrapper_filters_only_converted_audio_and_closes_both_on_setup_failure(self):
        class VoiceEngine:
            sample_rate = 48000
            chunk_size = 624
            last_inference_ms = .8
            closed = False

            def process(self, x):
                return x*.2

            def close(self):
                self.closed = True

        original = VoiceEngine()
        wrapper = EnhancedEngine(original, suppressor=StreamingNoiseSuppressor('strong', OneFrameDelay()))
        self.assertEqual(wrapper.enhancement_delay_ms, 20.)
        source = np.full(624, .5, np.float32)
        first, second = wrapper.process(source), wrapper.process(source)
        np.testing.assert_array_equal(first, np.zeros(624))
        np.testing.assert_allclose(second[336:], .1, atol=1e-7)
        self.assertEqual(wrapper.last_inference_ms, .8)
        self.assertGreaterEqual(wrapper.last_denoise_ms, 0.)
        wrapper.close()
        self.assertTrue(original.closed)
        self.assertTrue(wrapper.suppressor.closed)
        broken = VoiceEngine()
        with patch('noise_suppression.StreamingNoiseSuppressor', side_effect=RuntimeError('missing model')):
            with self.assertRaisesRegex(RuntimeError, 'missing model'):
                EnhancedEngine(broken)
        self.assertTrue(broken.closed)

    def test_keyboard_filter_precedes_conversion_for_all_output_filter_choices(self):
        for keyboard, treble in ((True, False), (False, True), (True, True)):
            with self.subTest(keyboard=keyboard, treble=treble):
                microphone = np.full(624, .3, np.float32)
                denoised = microphone * .25
                synthesized = microphone * .5
                softened = synthesized * .8
                engine = Mock(sample_rate=48000)
                engine.process.return_value = synthesized
                input_filter = Mock(delay_ms=20.)
                input_filter.process.return_value = denoised
                output_filter = Mock()
                output_filter.process.return_value = softened
                with (patch('noise_suppression.StreamingNoiseSuppressor', return_value=input_filter) as adapter,
                      patch('noise_suppression.TrebleSoftener', return_value=output_filter) as shelf):
                    wrapper = EnhancedEngine(engine, 'off', keyboard_suppression=keyboard, soften_treble=treble)
                    self.assertIs(wrapper.process(microphone), softened if treble else synthesized)
                    self.assertIs(engine.process.call_args.args[0], denoised if keyboard else microphone)
                    if treble:
                        self.assertIs(output_filter.process.call_args.args[0], synthesized)
                    self.assertEqual(wrapper.keyboard_filter_delay_ms, 20. if keyboard else 0.)
                    self.assertEqual(wrapper.enhancement_delay_ms, 0.)
                    self.assertIsNone(wrapper.last_denoise_ms)
                    wrapper.reset()
                    wrapper.close()
                self.assertEqual(adapter.call_count, int(keyboard))
                if keyboard:
                    adapter.assert_called_once_with('balanced', conditioning_gain=1.)
                self.assertEqual(shelf.call_count, int(treble))
                self.assertEqual(input_filter.reset.call_count, int(keyboard))
                self.assertEqual(input_filter.close.call_count, int(keyboard))
                self.assertEqual(output_filter.reset.call_count, int(treble))
                engine.close.assert_called_once()

    def test_vocal_fry_option_routes_processed_microphone_to_beatrice_and_resets(self):
        from engine_factory import create_engine

        microphone = np.full(624, .3, np.float32)
        cleaned = microphone * .75
        stabilized = cleaned * .8
        converted = stabilized * .2
        engine = Mock(sample_rate=48000)
        engine.process.return_value = converted
        keyboard = Mock(delay_ms=20.)
        keyboard.process.return_value = cleaned
        fry = Mock()
        fry.process.return_value = stabilized
        settings = dict(engine_type='beatrice', keyboard_suppression=True, vocal_fry_suppression=True)
        with (patch('engine_beatrice.BeatriceEngine', return_value=engine),
              patch('noise_suppression.StreamingNoiseSuppressor', return_value=keyboard),
              patch('vocal_fry.VocalFrySuppressor', return_value=fry)):
            wrapper = create_engine(settings, 1)
            self.addCleanup(wrapper.close)
            self.assertIs(wrapper.process(microphone), converted)
            self.assertIs(keyboard.process.call_args.args[0], microphone)
            self.assertIs(fry.process.call_args.args[0], cleaned)
            self.assertIs(engine.process.call_args.args[0], stabilized)
            wrapper.reset()
            fry.reset.assert_called_once()
            engine.reset.assert_called_once()

    def test_missing_vocal_fry_preference_keeps_existing_beatrice_path(self):
        from engine_factory import create_engine

        engine = Mock()
        with patch('engine_beatrice.BeatriceEngine', return_value=engine):
            self.assertIs(create_engine(dict(engine_type='beatrice'), 1), engine)

    def test_treble_softener_keeps_lower_voice_frequencies_and_crosses_blocks_continuously(self):
        time = np.arange(48000) / 48000
        for hz, expected_db in ((500, 0.), (5000, -1.25), (12000, -2.47)):
            signal = np.sin(2 * np.pi * hz * time).astype(np.float32)
            filter = TrebleSoftener()
            reference = filter.process(signal)
            filter.reset()
            streamed = np.concatenate([filter.process(part) for part in np.array_split(signal, 77)])
            np.testing.assert_array_equal(streamed, reference)
            gain_db = 10 * np.log10(np.mean(streamed[624:]**2) / np.mean(signal[624:]**2))
            self.assertAlmostEqual(gain_db, expected_db, delta=.08)


@unittest.skipUnless((ROOT/'native/rnnoise.dll').is_file(), 'build official RNNoise DLL first')
class NativeTests(unittest.TestCase):
    def test_real_neural_model_is_finite_silent_after_reset_and_closes(self):
        native = RNNoise()
        self.addCleanup(native.close)
        zeros = np.zeros(FRAME, np.float32)
        for _ in range(10):
            np.testing.assert_array_equal(native.process(zeros), zeros)
        t = np.arange(FRAME*30)/48000.
        signal = (.1*np.sin(2*np.pi*160*t)+.03*np.sin(2*np.pi*320*t)).astype(np.float32)
        output = np.concatenate([native.process(signal[i:i+FRAME]) for i in range(0, len(signal), FRAME)])
        self.assertTrue(np.isfinite(output).all())
        self.assertGreater(float(np.max(np.abs(output))), 1e-6)
        native.reset()
        np.testing.assert_array_equal(native.process(zeros), zeros)
        native.close()
        with self.assertRaises(RuntimeError):
            native.process(zeros)


if __name__ == '__main__':
    unittest.main()

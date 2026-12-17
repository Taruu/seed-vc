import unittest
from unittest.mock import patch

import numpy as np
import torch

from modules.bigvgan.bigvgan import BigVGAN
from modules.v2.vc_wrapper import VoiceConversionWrapper


class V2AudioTest(unittest.TestCase):
    def setUp(self):
        # Audio assembly only. No weights or GPU required.
        self.wrapper = VoiceConversionWrapper.__new__(VoiceConversionWrapper)
        torch.nn.Module.__init__(self.wrapper)
        self.wrapper.sr = 22050
        self.wrapper.bitrate = "128k"
        self.wrapper.overlap_frame_len = 2
        self.chunks = []

    def test_only_streaming_v2_defers_bigvgan_clamping(self):
        vocoder = BigVGAN.__new__(BigVGAN)
        torch.nn.Module.__init__(vocoder)
        vocoder.conv_pre = vocoder.activation_post = vocoder.conv_post = torch.nn.Identity()
        vocoder.num_upsamples = 0
        vocoder.use_tanh_at_final = False
        self.wrapper.vocoder = vocoder
        x = torch.tensor([1.5, 1.25, -2.0])
        torch.testing.assert_close(vocoder(x), x.clamp(-1, 1))
        torch.testing.assert_close(self.wrapper._vocode_chunk(x), x)
        vocoder.use_tanh_at_final = True
        torch.testing.assert_close(self.wrapper._vocode_chunk(x), x.tanh())

    def chunk(self, samples, last, frames=0, previous=None, stream=True):
        return self.wrapper._stream_wave_chunks(
            torch.tensor([samples]), frames, torch.empty(1, 1, len(samples)), 2,
            self.chunks, previous, last, stream,
        )

    @patch("modules.v2.vc_wrapper.AudioSegment")
    def test_hot_peaks_keep_polarity_in_preview_and_wav(self, segment):
        _, _, done, _, (rate, wave) = self.chunk([1.5, -1.5, 0.75], True)
        self.assertTrue(done)
        self.assertEqual(rate, 22050)
        pcm = np.frombuffer(segment.call_args.args[0], dtype=np.int16)
        np.testing.assert_allclose(wave, [0.98, -0.98, 0.49], atol=1e-6)
        np.testing.assert_allclose(pcm / 32767, wave, atol=1/32767)

    def test_quiet_audio_is_unchanged(self):
        for samples in ([0., 0.], [0.5, -0.25]):
            self.chunks.clear()
            _, _, done, preview, wave = self.chunk(samples, True, stream=False)
            self.assertTrue(done)
            self.assertIsNone(preview)
            np.testing.assert_array_equal(wave, samples)

    @patch("modules.v2.vc_wrapper.AudioSegment")
    def test_overlap_and_single_gain_across_chunks(self, segment):
        frames, prev, done, _, wave = self.chunk([0.5, 0., 0.5, 0.], False)
        self.assertFalse(done)
        self.assertIsNone(wave)
        self.assertEqual(frames, 2)
        frames, prev, done, _, _ = self.chunk([1., 1., 0., 0.], False, frames, prev)
        self.assertFalse(done)
        self.assertEqual(frames, 4)
        _, _, done, _, (_, wave) = self.chunk([2., 2., -2.], True, frames, prev)
        self.assertTrue(done)
        self.assertEqual(segment.call_count, 3)
        np.testing.assert_allclose(wave, [0.245, 0., 0.245, 0.49, 0., 0.98, -0.98], atol=1e-6)

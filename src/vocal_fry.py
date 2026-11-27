"""Causal input conditioning for detectable period-doubled vocal fry."""
from __future__ import annotations

import numpy as np


class VocalFrySuppressor:
    """Reduce subharmonics that disagree with the recent modal pitch.

    Look for a low, repeatable two-cycle pattern with useful similarity at half
    its period. When found, blend consecutive short cycles so their alternating
    component cancels. The filter uses only audio already received and retains
    the incoming rhythm and sample count.
    """

    delay_ms = 0.
    _downsample = 6
    _hop = 240  # 5 ms at 48 kHz
    _fade_samples = 240
    _strength = np.float32(.45)
    _analysis_rate = 8000
    _template = 192
    _min_lag = 23
    _max_lag = 220
    _history_size = (_template + _max_lag) * _downsample
    _reference_lifetime = 240 // 5
    _texture_window = 72  # 1.5 ms

    def __init__(self):
        self._positions = np.arange(1, self._hop + 1)
        self.reset()

    def reset(self):
        self._history = np.zeros(self._history_size, dtype=np.float32)
        self._to_analysis = self._hop
        self._modal_lag = 0.
        self._quiet_hops = 0
        self._pending_modal = 0.
        self._pending_hops = 0
        self._modal_age = self._reference_lifetime
        self._repair_lag = 0.
        self._confirmations = 0
        self._active = False
        self._mix_position = 0

    def _analyze(self, waveform):
        self._modal_age += 1
        wave = waveform.reshape(-1, self._downsample).mean(axis=1, dtype=np.float64)
        reference = wave[-self._template:]
        centered = reference - reference.mean()
        reference_energy = np.dot(centered, centered)
        self._active = False
        latest = wave[-self._hop // self._downsample:]
        self._quiet_hops = self._quiet_hops + 1 if np.mean(latest**2) < .0002**2 else 0
        if self._quiet_hops >= 5:
            self._modal_age = self._reference_lifetime + 1
            self._modal_lag = 0.
            self._confirmations = 0
            self._pending_hops = 0
            return
        if reference_energy < self._template * .0002**2:
            self._confirmations = 0
            self._pending_hops = 0
            return

        windows = np.lib.stride_tricks.sliding_window_view(wave, self._template)
        sums = windows.sum(axis=1)
        energies = np.einsum('ij,ij->i', windows, windows) - sums**2 / self._template
        dot = np.einsum('ij,j->i', windows, centered)
        correlation = (dot / np.sqrt(np.maximum(energies * reference_energy, 1e-30)))[::-1]
        peaks = np.flatnonzero((correlation[1:-1] >= correlation[:-2])
                               & (correlation[1:-1] > correlation[2:])) + 1
        peaks = peaks[peaks >= self._min_lag]
        if not len(peaks):
            self._confirmations = 0
            self._pending_hops = 0
            return

        possible_octave = False
        if self._modal_age <= self._reference_lifetime:
            low = peaks[(peaks >= max(1.82 * self._modal_lag, self._analysis_rate / 95))
                        & (peaks <= 2.18 * self._modal_lag)]
            if len(low):
                long_lag = low[np.argmax(correlation[low])]
                long_lag = self._refine(lag=long_lag, correlation=correlation)
                half_lag = long_lag / 2
                short = int(half_lag)
                short_match = correlation[short] + (half_lag - short) * (
                    correlation[short + 1] - correlation[short])
                long_match = correlation[int(round(long_lag))]
                candidate = half_lag * self._downsample
                holding = self._mix_position and abs(candidate / self._repair_lag - 1.) <= .06
                minimum_short_match = .04 if holding else .12
                possible_octave = long_match >= .68 and short_match >= minimum_short_match
                if possible_octave and long_match - short_match >= .17:
                    self._confirmations += 1
                    self._pending_hops = 0
                    if self._confirmations >= 2:
                        if not self._mix_position:
                            self._repair_lag = candidate
                        self._active = abs(candidate / self._repair_lag - 1.) <= .06
                    return

        self._confirmations = 0
        strongest = float(correlation[peaks].max())
        modal = peaks[correlation[peaks] >= max(.82, strongest - .075)]
        if len(modal):
            lag = self._refine(lag=modal[0], correlation=correlation)
            if lag <= self._analysis_rate / 65 and not (
                    possible_octave and lag >= 1.82 * self._modal_lag):
                self._track_modal(lag)
                return
        self._pending_hops = 0

    def _track_modal(self, lag):
        if self._modal_age <= self._reference_lifetime and abs(lag / self._modal_lag - 1.) <= .12:
            self._modal_lag += .25 * (lag - self._modal_lag)
            self._modal_age = 0
            self._pending_hops = 0
            return

        # An onset transient can resemble a shorter period for a single hop.
        # Replace a reference only after several consistent modal windows.
        if self._pending_hops and abs(lag / self._pending_modal - 1.) <= .12:
            self._pending_hops += 1
            self._pending_modal += .25 * (lag - self._pending_modal)
        else:
            self._pending_hops = 1
            self._pending_modal = lag
        if self._pending_hops == 3:
            self._modal_lag = self._pending_modal
            self._modal_age = 0
            self._pending_hops = 0

    @staticmethod
    def _refine(lag, correlation):
        left, center, right = correlation[lag-1:lag+2]
        curvature = left - 2 * center + right
        if curvature < -1e-8:
            return float(lag + .5 * (left - right) / curvature)
        return float(lag)

    def process(self, audio):
        if (not isinstance(audio, np.ndarray) or audio.dtype != np.float32
                or audio.ndim != 1 or not np.isfinite(audio).all()):
            raise ValueError('エッジ音の抑制には有効なモノラルfloat32音声が必要です。')
        if not len(audio):
            return audio.copy()

        waveform = np.concatenate((self._history, audio))
        result = audio.copy()
        start = self._history_size
        end = len(waveform)
        while start < end:
            size = min(end - start, self._to_analysis)
            stop = start + size
            if self._active or self._mix_position:
                self._blend(waveform, result, start, stop)
            self._to_analysis -= size
            if self._to_analysis == 0:
                self._analyze(waveform[stop-self._history_size:stop])
                self._to_analysis = self._hop
            start = stop
        self._history = waveform[-self._history_size:].copy()
        return result

    def _blend(self, waveform, result, start, stop):
        positions = self._positions[:stop-start]
        if self._active:
            fade = np.minimum(self._mix_position + positions, self._fade_samples)
        else:
            fade = np.maximum(self._mix_position - positions, 0)
        self._mix_position = int(fade[-1])
        delay = int(self._repair_lag)
        fraction = np.float32(self._repair_lag - delay)
        earlier = waveform[start-delay:stop-delay].astype(np.float64)
        delayed = earlier + fraction * (waveform[start-delay-1:stop-delay-1] - earlier)
        dry = waveform[start:stop]
        weight = fade * (self._strength / self._fade_samples)
        weight *= self._voicing_weight(waveform, start, stop)
        result[start-self._history_size:stop-self._history_size] = dry + weight * (delayed - dry)

    def _voicing_weight(self, waveform, start, stop):
        """Release on weak or high-frequency input at a consonant or pause."""
        recent = waveform[start-self._texture_window:stop].astype(np.float64)
        differences = np.diff(recent)
        recent = np.lib.stride_tricks.sliding_window_view(recent[1:], self._texture_window)
        differences = np.lib.stride_tricks.sliding_window_view(differences, self._texture_window)
        power = np.einsum('ij,ij->i', recent, recent)
        difference_power = np.einsum('ij,ij->i', differences, differences)
        texture = difference_power / np.maximum(power, 1e-30)
        tonal = np.clip((.30**2 - texture) / (.30**2 - .15**2), 0., 1.)
        level = np.einsum('ij,ij->i', recent[:, -24:], recent[:, -24:]) / 24
        audible = np.clip((level - .00006**2) / (.0002**2 - .00006**2), 0., 1.)
        return tonal * audible

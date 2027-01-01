# Public API and Compatibility Policy / 公開 API・互換性方針

Wandas is a 0.x project, so compatibility changes can still occur.
Wandasは0.xのプロジェクトのため、後方互換性を損なう変更が入る場合があります。

- A change to a stable public API normally emits a runtime deprecation warning
  and keeps the replacement API available during migration.
- Migration guidance is recorded in the applicable release notes.
- Readers reject unsupported WDF or Recipe schemas explicitly; they do not
  guess, silently upgrade, or reinterpret unknown data.
- Loading a saved Recipe: a release loads the Recipe operation versions written
  by the previous release. Older operation versions may be removed; loading a
  Recipe that uses one fails with an "unregistered operation" error, and the
  Recipe must be saved again with a supported release.
- Values of a saved Recipe: [tests](https://github.com/kasahart/wandas/blob/main/tests/pipeline/test_released_recipes.py)
  replay Recipes saved by released versions and compare the values with those of
  that release. When a wrong value is corrected, the value changes; the release
  notes record it, and whether saved Recipes change too.
- Signatures, parameters, returns, exceptions, units, and numerical behavior are
  authoritative in the generated [API Reference](../api/index.md) and its
  Python docstrings.
- `BaseFrame.astype(dtype)` is an additive 0.7.1 lazy, immutable numerical API. Version
  1 supports `float32`/`float64` for real or integer Frames and
  `complex64`/`complex128` for complex Frames. It records the normalized dtype in
  lineage and Recipe ID `wandas.frame.astype`; cross-domain and other output dtypes
  are rejected without changing WDF or Recipe schema versions.

安定した公開APIを変更する場合は、原則としてruntime deprecation warningを出し、
移行方法をrelease notesに記載します。未対応のWDF／Recipe schemaは推測せず明示的に失敗します。
Recipeの操作versionは直前のリリースが書いたものまで読み込み、それより古いversionは削除する場合があります。
Recipeの値は、公開済みの版が保存したRecipeをやり直す[試験](https://github.com/kasahart/wandas/blob/main/tests/pipeline/test_released_recipes.py)で、その版の値と比べています。
値の誤りを直すと値は変わります。そのことと、保存済みのRecipeの値も変わるかどうかをrelease notesに記載します。
API詳細は生成された[API Reference](../api/index.md)とPython docstringを正本とします。

- `inspect` is additive audio-header preflight. It accepts built-in local audio,
  bytes and seekable binary streams, and creates neither PCM nor a Dask graph.
  CSV, WDF, URL downloads and custom readers are outside that guarantee.
- `frame_center_times` adds physical centers without changing `times`,
  `source_times`, plot, ISTFT or `get_frame_at` semantics. Unknown origin raises
  explicitly; history is never treated as persisted analysis state.
- WDF 0.5 is reserved for Spectrogram/Cepstrogram results with an explicit
  `frame_time_origin`. Other results still save as 0.4. The reader accepts both
  strict schemas; 0.4 has unknown physical centers. Older readers reject 0.5.
  Recipe schemas and operation versions are unchanged. See the
  [inspection and frame-time guide](../how-to/inspect-audio-and-frame-times.md).
- Element-wise NumPy ufuncs on a frame return a lazy frame. Arithmetic ufuncs
  record the operator Recipe operations, whose reverse forms accept an array
  input; other one- and two-input NumPy ufuncs record `wandas.numpy.ufunc`
  with the ufunc name (version 1 until the unit rules below, now version 2).
  Ufuncs outside NumPy cannot be saved.
- Recipe schema 3 writes finite Python floats as plain JSON numbers. The reader
  accepts schemas 2 and 3; the writer emits 3. Older readers reject schema 3.
  Operation versions are unchanged.
- Recipe schema 4 adds a `steps` object naming other Frames of the graph. The
  writer emits it only for a plan with steps; a plan without steps is still
  written as schema 3. The reader accepts schemas 2 to 4. Older readers reject
  schema 4. Operation versions are unchanged.

- Sparse STFT requires the boolean opt-in `allow_sparse=True`. New STFT
  Recipes use operation version 2. Readers without version 2 reject new
  Recipes at load time. The Recipe document schema is unchanged.
- An omitted STFT `hop_length` now defaults to `win_length // 4`; version 2,
  released in 0.9.0, uses the new default. Operation versions are unchanged.
- FFT and cepstrum window the available samples before zero-padding to
  `n_fft`, so short inputs keep their amplitude. New Recipes use operation
  version 3; released version 2 replays its zero-pad-then-window numerics. `SpectralFrame` and `CepstralFrame` gain
  `win_length` (default `n_fft`), which `ifft()` uses to undo the window gain;
  Welch and STFT frames record theirs, and spectral envelopes inherit the
  cepstrum's. IFFT therefore also moves to version 3, and released version 2
  replays the `n_fft`-window gain. WDF keeps the original
  SpectralFrame and CepstralFrame fields when `win_length == n_fft`; a shorter
  window adds `win_length`, which older readers reject explicitly. Frame-frame
  arithmetic on either frame type rejects operands whose `win_length` differs.
- `welch(n_fft=0)` passes `0` through and raises `ValueError` instead of
  running with `n_fft=win_length`. New Welch Recipes use operation version 3;
  released version 2 replays the `win_length` fallback.
- `sum()` and `mean()` keep the reference shared by all channels and the first
  channel's source-time offset instead of resetting the reference to the unit
  default and differing offsets to 0. New Recipes use operation version 2;
  released version 1 replays the resets.
- `noct_synthesis` converts the peak-amplitude bins to RMS and divides them by
  the square root of the analysis window's equivalent noise bandwidth before
  MoSQITo sums each band, using the frame's `window` and `win_length`. New
  Recipes use operation version 3; released version 2 replays the unconverted
  numerics. `SpectralFrame` frame-frame
  arithmetic rejects operands whose `window` differs.
- High-pass, low-pass and band-pass filters run as second-order sections.
  New Recipes use operation version 2; released version 1 replays the
  transfer-function `filtfilt` numerics, including their divergence at high
  orders and low cutoffs. Readers without version 2 reject new Recipes at load
  time. The Recipe document schema is unchanged.
- The A/B/C frequency-weighting filters keep the bilinear transform only for
  the low-frequency poles and fit the high-frequency section to the analog
  curve, so they no longer attenuate too much near Nyquist. New
  `a_weighting` Recipes use operation version 2, and `rms_trend` and
  `sound_level` use version 3; released `a_weighting` version 1 and
  `rms_trend`/`sound_level` version 2 replay the bilinear-only filter.
  Readers without the new versions reject new Recipes at load time. The
  Recipe document schema is unchanged.
- `loudness_zwtv`, `roughness_dw`, `roughness_dw_spec` and `sharpness_din`
  set the result channel unit to `sone`, `asper`, `asper/Bark` and `acum`
  with reference 1.0 instead of keeping the input unit. New Recipes use
  operation version 2; released version 1 replays the input unit. Values are
  unchanged. Readers without version 2 reject new Recipes at load time. The
  Recipe document schema is unchanged.
- `ChannelCalibration` gains `level` (`"amplitude"` by default, `"power"` or
  `"none"`). Calibration snapshots and Recipe parameters write it only when it
  is not `"amplitude"`; WDF adds a `channel_level` variable only in that case,
  which older readers reject explicitly. Amplitude-only frames, Recipes and
  WDF files keep their schemas. Operation versions are unchanged.
- Element-wise arithmetic (the `wandas.operator.*` operations,
  `wandas.numpy.ufunc` and `wandas.audio.power`) derives the result unit,
  reference and level kind by one table of rules instead of keeping the left
  operand's. New Recipes use operation version 2; released version 1 replays
  the kept units. Values are unchanged. Readers without version 2 reject new
  Recipes at load time. The Recipe document schema is unchanged.
- CSD and transfer-function units use the canonical unit form (`Pa^2`,
  `Pa*s/m`) instead of joined text (`Pa*Pa`, `Pa/m/s`). WDF readers accept the
  released spellings and return the canonical form; older readers reject the
  new spellings in files explicitly. Operation versions are unchanged, so
  Recipes saved by 0.13.1 replay with the canonical unit text as well; this
  exception is recorded in the release notes.
- `ChannelFrame.trim()` rounds times to the nearest sample (halves up) instead
  of truncating them. New `wandas.frame.time_slice` Recipes use operation
  version 2; released version 1 replays the truncation. Readers without
  version 2 reject new Recipes at load time. The Recipe document schema is
  unchanged.
- Sparse Spectrogram/Cepstrogram results save as WDF 0.6 with explicit sparse
  constructor state. Non-sparse results retain WDF 0.4/0.5. Older readers reject
  0.6 explicitly. Cepstrum, liftering and spectral-envelope conversion preserve
  sparse time axes; ISTFT still requires overlapping windows.
- Spectrograms from `stft()` record the analysed signal length
  (`SpectrogramFrame.signal_length`) and save as WDF 0.7, which also carries
  their origin and any sparse state. Cepstrograms and spectrograms without a
  known length keep WDF 0.4/0.5/0.6. Older readers reject 0.7 explicitly.
- `resampling()` uses a longer anti-aliasing filter. New Recipes use operation
  version 2; released version 1 replays the default filter of SciPy's
  `resample_poly`. Readers without version 2 reject new Recipes at load time.
  The Recipe document schema is unchanged.
- `loudness_zwtv()` and `sharpness_din()` lower rates above 48 kHz with that
  longer filter, which moves their values by 0.2 % or less (more at the start
  of a recording that begins in the middle of a sound with nothing below about 13 kHz). New Recipes use
  operation version 3; released versions 1 and 2 replay the earlier filter.
  Readers without version 3 reject new Recipes at load time. The Recipe
  document schema is unchanged.
- `resampling()` takes a ratio that is not simple to 8 significant digits. New
  Recipes use operation version 3, and those of `loudness_zwtv()` and
  `sharpness_din()`, which lower rates above 48 kHz the same way, version 4;
  released versions 2 and 3 replay the longer ratio, or the FFT method for rates
  that are almost equal. Readers without the new versions reject new Recipes at
  load time. The Recipe document schema is unchanged.

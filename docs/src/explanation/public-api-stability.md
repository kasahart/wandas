# Public API and Compatibility Policy / 公開 API・互換性方針

Wandas is a 0.x project, so compatibility changes can still occur.
Wandasは0.xのプロジェクトのため、後方互換性を損なう変更が入る場合があります。

- A change to a stable public API normally emits a runtime deprecation warning
  and keeps the replacement API available during migration.
- Migration guidance is recorded in the applicable release notes.
- Readers reject unsupported WDF or Recipe schemas explicitly; they do not
  guess, silently upgrade, or reinterpret unknown data.
- Whether a saved Recipe loads and whether it gives the same value are two
  separate promises; see [Saved Recipes](#saved-recipes-recipe).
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
保存したRecipeが「読める」ことと「同じ値になる」ことは、[別々に約束します](#saved-recipes-recipe)。
API詳細は生成された[API Reference](../api/index.md)とPython docstringを正本とします。

## Saved Recipes / 保存したRecipe

There are two separate promises for a Recipe saved by an earlier release:

- **It loads**: `RecipePlan.load()` accepts it.
- **It gives the same value**: on the same input, the result matches the release
  that wrote the Recipe within 1e-6 dB for levels, and within 1e-9 of the largest
  value of the channel for the others. Units, references and the Frame type match
  too. The last digits can differ, because NumPy and SciPy versions differ.

保存済みのRecipeへの約束は、次の2つに分かれます。

- **読める**: `RecipePlan.load()`で読み込めます。
- **同じ値になる**: 同じ入力なら、結果がRecipeを書いた版の値と一致します。許容差は、レベルが1e-6 dB、
  ほかはチャンネルの最大値の1e-9倍です。単位、基準値、Frameの型も一致します。NumPyやSciPyの版が
  違うため、最後の桁は変わることがあります。

### What is promised, and for how long / 約束の範囲と期間

| Recipe | It loads / 読める | It gives the same value / 同じ値になる |
| --- | --- | --- |
| The processing in the table below / 下の表の処理 | For 12 months / 12か月 | For 12 months, except for corrections / 12か月（誤りの修正を除く） |
| Any other built-in processing / それ以外の組み込みの処理 | In the release after the one that wrote it / 書いた版の次の版で | In the release after the one that wrote it, except for corrections; not every operation is tested / 書いた版の次の版で（誤りの修正を除く）。全部の操作を試験してはいない |

The 12 months start on the day the release that wrote the Recipe was published on
PyPI. They cover the processing below, with these settings and in this order, because
that is what [the tests](https://github.com/kasahart/wandas/blob/main/tests/pipeline/test_released_recipes.py)
replay from Recipes that released versions saved. The same operations with other
settings usually replay as well, but no test compares them with the earlier release.
The tests calibrate one channel with `ChannelCalibration(2.5, unit="Pa")` and the other
with `ChannelCalibration(9.8, unit="m/s^2", ref=1e-6)`.

12か月は、Recipeを書いた版がPyPIで公開された日から数えます。対象は、下の表の処理を、この設定と
順番で使ったRecipeです。公開済みの版が保存したRecipeを
[試験](https://github.com/kasahart/wandas/blob/main/tests/pipeline/test_released_recipes.py)で
やり直しているのが、この範囲だからです。同じ操作を別の設定で使ったRecipeも、たいていはやり直せますが、
前の版の値と比べる試験はありません。試験の校正は、1つのチャンネルが
`ChannelCalibration(2.5, unit="Pa")`、もう1つが`ChannelCalibration(9.8, unit="m/s^2", ref=1e-6)`です。

| Name in the tests / 試験での名前 | Processing after `with_calibration()` / `with_calibration()`の後の処理 | Written by / 書いた版 |
| --- | --- | --- |
| `calibrated_sound_level` | `sound_level(freq_weighting="A", time_weighting="Fast", dB=True)` | 0.9.0 or later / 0.9.0以降 |
| `calibrated_rms_trend` | `rms_trend(frame_length=256, hop_length=128, dB=True, Aw=True)` | 0.9.0 or later / 0.9.0以降 |
| `filtered_spectrum` | `high_pass_filter(cutoff=100)`, `low_pass_filter(cutoff=2_000)`, `fft()` | 0.9.0 or later / 0.9.0以降 |
| `averaged_spectrum` | `remove_dc()`, `a_weighting()`, `welch(n_fft=512)` | 0.9.0 or later / 0.9.0以降 |
| `octave_bands` | `noct_spectrum(fmin=100, fmax=2_500, n=3)` | 0.9.0 or later / 0.9.0以降 |

After these periods an operation version may be removed. Loading a Recipe that uses it
then fails with an "unregistered operation" error; build the processing again with a
supported release and save it. Recipes written before 0.9.0 are already in this state
when they use operation versions that 0.10.0 removed. An earlier release never promises
to load a Recipe written by a later one.

期間を過ぎた操作versionは削除することがあります。それを使うRecipeは、読み込み時に
「unregistered operation」エラーになるので、対応する版で処理を作り直して保存してください。0.9.0より前の版が
書いたRecipeのうち、0.10.0で削除した操作versionを使うものは、すでに読めません。新しい版が書いたRecipeを
古い版で読めることは約束しません。

### When a wrong value is corrected / 値の誤りを直したとき

A correction changes the value, and the release notes say so. They also say which of
these applies to saved Recipes:

- Normally the corrected calculation gets a new operation version. New results change;
  a Recipe that is already saved keeps the value of its release, including the error.
  Build the processing again and save it to get the corrected value.
- When the earlier value should not be reproduced, the correction reaches saved
  Recipes too. They still load, but give the corrected value, even within the 12
  months. The release notes link the maintainer's decision.

誤りを直すと値は変わり、そのことをrelease notesに書きます。保存済みのRecipeが次のどちらになるかも書きます。

- 通常は、直した計算に新しい操作versionを付けます。新しく計算した結果は変わりますが、保存済みのRecipeは、
  誤りも含めて、書いた版の値のままです。直した値を得るには、処理を作り直して保存してください。
- 以前の値を再現すべきでないときは、保存済みのRecipeの値も変わります。読み込みはできますが、12か月の
  間でも、直した後の値になります。release notesにメンテナーの判断へのリンクを載せます。

### WDF files / WDFファイル

The 12 months do not cover WDF for now, and no other period is promised for WDF files.
This release reads WDF 0.4 to 0.7 and rejects other versions with an error.

12か月の約束に、今のところWDFは含みません。WDFには、ほかの期間の約束もありません。この版が読めるのは
WDF 0.4〜0.7で、ほかのversionはエラーになります。

## Recorded changes / これまでの変更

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

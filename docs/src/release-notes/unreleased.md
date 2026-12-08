# Unreleased changes

Changes after [Wandas 0.14.1](v0.14.1.md).

0.14.1以降の変更です。

## Added / 追加

- `SpectralFrame.find_peaks()` can keep only the peaks that stand over the
  noise floor, for the spectrum of one window, where prominence alone also
  keeps noise bins ([#729](https://github.com/kasahart/wandas/issues/729)).
  `min_over_floor_db` sets the height over the floor; `floor="median"` takes
  the median level of the whole spectrum, and `floor="local_mean"` with
  `floor_half_width_hz` the mean level around each peak (the moving-average
  condition of `librosa.util.peak_pick`). `min_level_db` drops peaks under a
  level, and bins under it count as that level in the floor. All are off by
  default, so existing calls give the same peaks.
  `SpectralFrame.find_peaks()`が、ノイズの床より十分高いピークだけを残せるようになりました
  （[#729](https://github.com/kasahart/wandas/issues/729)）。平均していない1窓のスペクトルでは、
  突出度だけだとノイズのビンも残るためです。`min_over_floor_db`で床からの高さを指定し、
  床は`floor="median"`ならスペクトル全体の中央値、`floor="local_mean"`と`floor_half_width_hz`なら
  各ピークの前後の平均レベル（`librosa.util.peak_pick`の移動平均の条件）です。`min_level_db`は
  それより低いピークを除き、床を求めるときもそれより低いビンをその値として数えます。どれも既定では
  使わないので、これまでの呼び出しの結果は変わりません。

## Changed / 変更

- `welch()`, `csd()`, `coherence()` and `transfer_function()`, on a
  `ChannelFrame` and on its segments, compute 8- and 16-bit integer
  samples in float64 like every other operation
  ([#725](https://github.com/kasahart/wandas/issues/725)). They followed
  NumPy's promotion of those dtypes with float32 and returned float32
  (complex64). For such input the result dtype is now float64 (complex128) and
  values move at single-precision rounding: on 16-bit noise the Welch level by
  at most about 6e-6 dB and the coherence by about 3e-7. float32, float64 and
  32- and 64-bit integer input are unchanged. Recipe operation versions are
  not changed, because the earlier values differ only by that rounding; cast
  the input with `astype("float32")` to get single-precision results.
  `welch()`・`csd()`・`coherence()`・`transfer_function()`（`ChannelFrame`とその区間の両方）が、
  8・16ビット整数の入力を他の操作と同じくfloat64で計算するようになりました
  （[#725](https://github.com/kasahart/wandas/issues/725)）。これまではNumPyの型昇格に従って
  float32（complex64）を返していました。該当する入力では結果がfloat64（complex128）になり、
  値は単精度の丸めの範囲で動きます（16ビットのノイズでWelchのレベルが最大約6e-6 dB、
  コヒーレンスが約3e-7）。float32・float64・32/64ビット整数の入力は変わりません。
  以前の値との差が丸めだけなので、Recipeの操作versionは変えていません。単精度の結果が必要なら
  入力を`astype("float32")`で変換してください。

## Compatibility and migration / 互換性と移行

Results of `welch()`, `csd()`, `coherence()` and `transfer_function()` on 8- and 16-bit
integer input change dtype and move at single-precision rounding, including replays of
saved Recipes. No other input is affected.

8・16ビット整数の入力に対する`welch()`・`csd()`・`coherence()`・`transfer_function()`の結果は、
保存済みRecipeの再生を含めて、dtypeが変わり、値が単精度の丸めの範囲で動きます。ほかの入力は変わりません。

| Affected surface or artifact | Classification | Deprecation start | Replacement or migration | Removal/change version | Exception reason and decision link |
| --- | --- | --- | --- | --- | --- |
| `welch()`, `csd()`, `coherence()`, `transfer_function()` on a `ChannelFrame` and its segments, and the `wandas.audio.welch` (version 3), `wandas.audio.csd`, `wandas.audio.coherence` and `wandas.audio.transfer_function` (version 2) Recipe nodes, on int8, int16, uint8 or uint16 input | Stable / Serialized, numeric and dtype change at rounding level without a version bump | None | Results are float64 (complex128) instead of float32 (complex64) and differ from earlier results at single-precision rounding (Welch level by at most about 6e-6 dB on 16-bit noise); cast the input with `astype("float32")` to get single-precision results | Unreleased | These operations now follow the documented rule that integer input is computed in float64; the operation versions stay because only rounding changes; maintainer decision [#725](https://github.com/kasahart/wandas/issues/725#issuecomment-7505952157) |

# Unreleased changes

Changes after [Wandas 0.14.1](v0.14.1.md).

0.14.1以降の変更です。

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

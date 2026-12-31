# Unreleased changes

Changes after [Wandas 0.18.0](v0.18.0.md).

0.18.0以降の変更です。

## Added / 追加

- `welch()` with `average="mean"`, `rms` and `leq()` read a long recording block by
  block when it comes straight from a file, also after `a_weighting()`. The memory they
  need no longer grows with the length. This applies to files that decode exactly from any
  sample, such as WAV, AIFF and FLAC, longer than about one million samples over all
  channels (with more than 64 channels, longer than 16,384 samples each). Nothing changes in how they are called, and the result Frame, its metadata and
  its Recipe are the same. [#837](https://github.com/kasahart/wandas/issues/837)

  ファイルから直接読んだ長い録音では、`welch()`（`average="mean"`）、`rms`、`leq()`が、
  少しずつ読みながら計算します。`a_weighting()`の後でも同じです。必要なメモリが録音の長さに
  比例して増えなくなりました。対象は、WAV、AIFF、FLACなど、どのサンプルからでも正確に
  読めるファイルで、全チャンネル合計で約100万サンプルを超えるもの
  （64チャンネルより多いときは、1チャンネルが16,384サンプルを超えるもの）です。呼び出し方、
  結果のFrame、metadata、Recipeは変わりません。
  [#837](https://github.com/kasahart/wandas/issues/837)
- `noct_spectrum()` also reads a long file block by block, with one task for each channel
  (at most eight tasks). Files read as float32 are still read at once when a band lies far
  below the sampling rate (below about 1/4000 of it: 12 Hz at 48 kHz, 48 Hz at 192 kHz),
  because SciPy's float32 rounding would change the level there. [#838](https://github.com/kasahart/wandas/issues/838)

  `noct_spectrum()`も、長いファイルを少しずつ読みながら計算します。チャンネルごとに
  （最大8つに分けて）並列に計算します。ただし、float32で読んだファイルで、サンプリング周波数の
  約1/4000（48 kHzで12 Hz、192 kHzで48 Hz）より低い帯域を含むときは、これまでどおり全体を一度に
  読みます。SciPyのfloat32の丸めで、その帯域のレベルが変わるためです。[#838](https://github.com/kasahart/wandas/issues/838)

## Compatibility / 互換性

| Surface | Class / change | Fallback | Migration | Target | Reason |
| --- | --- | --- | --- | --- | --- |
| `rms` and `leq()` of a long file | Stable, numeric change at rounding level | None | None needed; results match the earlier ones within the rounding of the input precision (about 1e-15 relative for float64, 1e-7 for float32). `welch()` and the A-weighted samples are identical | Next release | The energy is added up block by block in float64 [#837](https://github.com/kasahart/wandas/issues/837) |
| `noct_spectrum()` of a long file | Stable, numeric change at rounding level | None | None needed; float64 levels match the earlier ones within 1e-10 dB. For float32 samples SciPy decimates the lowest bands in float32; the levels match within 0.0001 dB | Next release | The band filters run block by block [#838](https://github.com/kasahart/wandas/issues/838) |

| 対象 | 分類・変更 | 代替動作 | 移行方法 | 対象version | 理由 |
| --- | --- | --- | --- | --- | --- |
| 長いファイルの`rms`と`leq()` | Stable、丸め程度の数値の変更 | なし | 対応は不要です。以前の値と、入力の精度の丸め誤差（float64で相対1e-15程度、float32で1e-7程度）の範囲で一致します。`welch()`とA特性後の波形は同じ値です | 次のリリース | エネルギーを区間ごとにfloat64で足すため [#837](https://github.com/kasahart/wandas/issues/837) |
| 長いファイルの`noct_spectrum()` | Stable、丸め程度の数値の変更 | なし | 対応は不要です。float64のレベルは以前の値と1e-10 dB以内で一致します。float32の波形では、SciPyが低い帯域の間引きをfloat32で計算するため、0.0001 dB以内の一致です | 次のリリース | 帯域フィルタを区間ごとにかけるため [#838](https://github.com/kasahart/wandas/issues/838) |

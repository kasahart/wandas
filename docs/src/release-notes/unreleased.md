# Unreleased changes

Changes after [Wandas 0.19.0](v0.19.0.md).

0.19.0以降の変更です。

## Documentation / ドキュメント

- The [compatibility policy](../explanation/public-api-stability.md) describes loading a
  saved Recipe and the values it gives separately.
  [#846](https://github.com/kasahart/wandas/issues/846)

  [互換性方針](../explanation/public-api-stability.md)で、保存したRecipeの読み込みと値を分けて
  説明しました。[#846](https://github.com/kasahart/wandas/issues/846)

- The new [Calculation Verification](../explanation/calculation-verification.md) page
  compares calibration, A-weighting, LAeq and FFT amplitude with values that do not come
  from wandas. The tables are computed when the site is built, and CI fails when a value
  leaves its tolerance. No computed value changes. [#844](https://github.com/kasahart/wandas/issues/844)

  [計算の検証](../explanation/calculation-verification.md)ページを追加しました。校正、A特性、LAeq、
  FFTの振幅を、wandas以外から得た値と比べます。表はサイトを組み立てるときに計算し、値が許容差を
  外れるとCIが失敗します。計算結果は変わりません。[#844](https://github.com/kasahart/wandas/issues/844)

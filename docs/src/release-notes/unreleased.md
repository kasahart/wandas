# Unreleased changes

Changes after [Wandas 0.19.0](v0.19.0.md).

0.19.0以降の変更です。

## Documentation / ドキュメント

- The [compatibility policy](../explanation/public-api-stability.md#saved-recipes-recipe)
  now promises separately that a saved Recipe loads and that it gives the same value.
  For five kinds of processing written by 0.9.0 or later, both hold for 12 months from
  the release that wrote the Recipe; before, the policy covered one release back. It
  also says what happens when a wrong value is corrected, and that WDF files are not
  covered. No behavior changes. [#846](https://github.com/kasahart/wandas/issues/846)

  [互換性方針](../explanation/public-api-stability.md#saved-recipes-recipe)で、保存したRecipeが「読める」ことと
  「同じ値になる」ことを分けて約束しました。0.9.0以降が書いた5種類の処理は、Recipeを書いた版の公開から
  12か月、両方を保ちます。これまでの約束は1つ前の版まででした。値の誤りを直したときの扱いと、WDFが
  対象外であることも書きました。動作は変わりません。[#846](https://github.com/kasahart/wandas/issues/846)

- The new [Calculation Verification](../explanation/calculation-verification.md) page
  compares calibration, A-weighting, LAeq and FFT amplitude with values that do not come
  from wandas. The tables are computed when the site is built, and CI fails when a value
  leaves its tolerance. No computed value changes. [#844](https://github.com/kasahart/wandas/issues/844)

  [計算の検証](../explanation/calculation-verification.md)ページを追加しました。校正、A特性、LAeq、
  FFTの振幅を、wandas以外から得た値と比べます。表はサイトを組み立てるときに計算し、値が許容差を
  外れるとCIが失敗します。計算結果は変わりません。[#844](https://github.com/kasahart/wandas/issues/844)

# Unreleased changes

Changes after [Wandas 0.15.0](v0.15.0.md).

0.15.0以降の変更です。

## Added / 追加

- Python 3.15 is supported and tested in CI on Ubuntu
  ([#735](https://github.com/kasahart/wandas/issues/735)). h5py, which the
  `io` extra uses for `.wdf` files, publishes no Python 3.15 wheel yet, so on
  3.15 `pip install "wandas[io]"` builds h5py from source and needs the HDF5
  library (for example `libhdf5-dev` on Ubuntu). Likewise the `marimo` extra
  builds loro (a Rust extension) from source on 3.15 and needs a Rust
  toolchain. `effects` cannot install on Intel macOS with 3.15 because numba
  has no wheel there. The core package and the other extras install from
  wheels (`ml` installs PyTorch only, as on 3.14).
  Python 3.15に対応し、CIのUbuntuで検証するようになりました
  （[#735](https://github.com/kasahart/wandas/issues/735)）。`io` extraが`.wdf`
  ファイルに使うh5pyはまだPython 3.15のwheelを公開していないため、3.15で
  `pip install "wandas[io]"`はh5pyをソースからビルドし、HDF5ライブラリ（Ubuntuなら
  `libhdf5-dev`など）が必要です。同じく`marimo` extraは3.15でloro（Rust製の拡張）を
  ソースからビルドするため、Rustツールチェーンが必要です。`effects`は、numbaにwheelが
  ないためIntel macOSの3.15では入りません。本体とほかのextraはwheelで入ります
  （`ml`は3.14と同じくPyTorchだけ）。

## Fixed / 修正

- `roughness_dw()` and `roughness_dw_spec()` analyse the windows of the requested
  `overlap` ([#744](https://github.com/kasahart/wandas/issues/744)). For every
  `overlap` other than 0 and 0.5 the result had the wrong number of values, at the
  wrong times: MoSQITo 1.2.1 uses the overlap length as the step between windows,
  so 0.75 advanced by 150 ms instead of 50 ms. Values at 0 and 0.5 (the default)
  are unchanged. The output sampling rate is now that of the step in whole samples;
  at input rates that are not a multiple of 5 Hz it moves slightly at every overlap
  (at 24414 Hz and 0.5, from 10 to 10.0016 Hz). `overlap=1.0`, which leaves no step between windows, now raises
  `ValueError`.
  `roughness_dw()`と`roughness_dw_spec()`が、指定した`overlap`どおりの窓を解析するように
  なりました（[#744](https://github.com/kasahart/wandas/issues/744)）。これまでは0と0.5以外の
  `overlap`で、値の数と時刻が誤っていました。MoSQITo 1.2.1が重なりの長さを窓の移動量として
  使うため、0.75では50 msではなく150 msずつ進んでいました。0と0.5（既定値）の値は
  変わりません。出力のサンプリング周波数は、整数サンプルの移動量から求めるようになりました。
  入力が5 Hzの倍数でないときは、どの`overlap`でもわずかに変わります（24414 Hz・0.5で
  10 Hzから10.0016 Hz）。窓が進まなくなる`overlap=1.0`は`ValueError`になります。
- `loudness_zwtv()` and `sharpness_din()` accept recordings sampled above 48 kHz
  ([#748](https://github.com/kasahart/wandas/issues/748)). They raised
  `ValueError` when the values were computed. The signal is now resampled to
  48 kHz first, with the same result as calling `resampling(48000)` before them.
  Results at 48 kHz and below are unchanged.
  `loudness_zwtv()`と`sharpness_din()`が、48 kHzを超える録音を扱えるようになりました
  （[#748](https://github.com/kasahart/wandas/issues/748)）。これまでは値を計算するときに
  `ValueError`になっていました。先に48 kHzへ変換して計算し、結果は`resampling(48000)`を
  先に呼んだときと同じです。48 kHz以下の結果は変わりません。
- `sharpness_din_st()` returns 0 acum for a channel below 0.1 sone, such as
  silence, as `sharpness_din()` already did
  ([#749](https://github.com/kasahart/wandas/issues/749)). Silence gave NaN, a
  tone at the hearing threshold could give infinity, and other sounds below
  0.1 sone gave a finite value. A channel that contains NaN still gives NaN.
  Results from 0.1 sone up are unchanged.
  `sharpness_din_st()`が、無音など0.1 soneに満たないチャンネルで0 acumを返すようになりました
  （[#749](https://github.com/kasahart/wandas/issues/749)）。`sharpness_din()`と同じ扱いです。
  これまでは無音でNaN、聴こえる限界の純音で無限大になることがあり、0.1 sone未満の音では
  有限の値を返していました。NaNを含むチャンネルは引き続きNaNです。0.1 sone以上の結果は
  変わりません。
- `loudness_zwtv()` and `sharpness_din()` declare as many time steps as they
  compute ([#752](https://github.com/kasahart/wandas/issues/752)). When the
  recording did not end on a 2 ms step, `n_samples` and `time` were one short,
  and `save()` and `to_dataframe()` raised an error. The values are unchanged;
  the last, partly filled step now has its time.
  `loudness_zwtv()`と`sharpness_din()`の示す時刻の数が、計算した値の数と一致するようになりました
  （[#752](https://github.com/kasahart/wandas/issues/752)）。録音の長さが2 msで割り切れないとき、
  `n_samples`と`time`が1つ少なく、`save()`と`to_dataframe()`がエラーになっていました。値は
  変わりません。2 msに満たない最後の区間にも時刻が付きます。

## Compatibility and migration / 互換性と移行

| Affected surface or artifact | Classification | Deprecation start | Replacement or migration | Removal/change version | Exception reason and decision link |
| --- | --- | --- | --- | --- | --- |
| `roughness_dw()` and `roughness_dw_spec()` with an `overlap` other than 0 and 0.5, and the `wandas.audio.roughness_dw` and `wandas.audio.roughness_dw_spec` Recipe nodes with such an `overlap`; for input rates that are not a multiple of 5 Hz, the output sampling rate at every `overlap` | Stable / Serialized, numeric fix without a version bump | None | Compute again to get the values of the requested windows; replace `overlap=1.0` with a value below 1.0 | Unreleased | The earlier results disagreed with their own declared shape and sampling rate, so they are not replayed; maintainer decision [#744](https://github.com/kasahart/wandas/issues/744#issuecomment-8128746437) |
| `sharpness_din_st()` of a channel below 0.1 sone | Stable, numeric fix | None | Test for `== 0` instead of `np.isnan()` to find channels too quiet to have a sharpness | Unreleased | The steady-state and time-varying results disagreed; maintainer decision [#749](https://github.com/kasahart/wandas/issues/749#issuecomment-8128677271) |
| `n_samples` and `time` of `loudness_zwtv()` and `sharpness_din()` for a recording that does not end on a 2 ms step | Stable, metadata fix without a version bump | None | None; values are unchanged | Unreleased | The declared length was one less than the number of values [#752](https://github.com/kasahart/wandas/issues/752) |

| 対象 | 分類 | 非推奨の開始 | 置き換え・移行 | 変更version | 例外の理由と判断 |
| --- | --- | --- | --- | --- | --- |
| `overlap`が0と0.5以外の`roughness_dw()`・`roughness_dw_spec()`と、そのような`overlap`のRecipeノード`wandas.audio.roughness_dw`・`wandas.audio.roughness_dw_spec`。入力が5 Hzの倍数でないときは、すべての`overlap`の出力サンプリング周波数 | Stable / Serialized、versionを上げない数値の修正 | なし | 指定した窓の値を得るには計算し直す。`overlap=1.0`は1.0より小さい値に変える | 未リリース | 以前の結果は、自身が示す形とサンプリング周波数に合っていないため再生しない。メンテナー判断 [#744](https://github.com/kasahart/wandas/issues/744#issuecomment-8128746437) |
| 0.1 soneに満たないチャンネルの`sharpness_din_st()` | Stable、数値の修正 | なし | 小さすぎてシャープネスを持たないチャンネルは、`np.isnan()`ではなく`== 0`で見つける | 未リリース | 定常と時間変化の結果が食い違っていたため。メンテナー判断 [#749](https://github.com/kasahart/wandas/issues/749#issuecomment-8128677271) |
| 長さが2 msで割り切れない録音の、`loudness_zwtv()`と`sharpness_din()`の`n_samples`と`time` | Stable、versionを上げないメタデータの修正 | なし | 対応不要。値は変わらない | 未リリース | 示す長さが値の数より1つ少なかったため [#752](https://github.com/kasahart/wandas/issues/752) |

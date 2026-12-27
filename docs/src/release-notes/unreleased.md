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
  so 0.75 advanced by 150 ms instead of 50 ms. Results at 0 and 0.5 (the default)
  are unchanged. `overlap=1.0`, which leaves no step between windows, now raises
  `ValueError`.
  `roughness_dw()`と`roughness_dw_spec()`が、指定した`overlap`どおりの窓を解析するように
  なりました（[#744](https://github.com/kasahart/wandas/issues/744)）。これまでは0と0.5以外の
  `overlap`で、値の数と時刻が誤っていました。MoSQITo 1.2.1が重なりの長さを窓の移動量として
  使うため、0.75では50 msではなく150 msずつ進んでいました。0と0.5（既定値）の結果は
  変わりません。窓が進まなくなる`overlap=1.0`は`ValueError`になります。

## Compatibility and migration / 互換性と移行

| Affected surface or artifact | Classification | Deprecation start | Replacement or migration | Removal/change version | Exception reason and decision link |
| --- | --- | --- | --- | --- | --- |
| `roughness_dw()` and `roughness_dw_spec()` with an `overlap` other than 0 and 0.5, and the `wandas.audio.roughness_dw` and `wandas.audio.roughness_dw_spec` Recipe nodes with such an `overlap` | Stable / Serialized, numeric fix without a version bump | None | Compute again to get the values of the requested windows; replace `overlap=1.0` with a value below 1.0 | Unreleased | The earlier results disagreed with their own declared shape and sampling rate, so they are not replayed [#744](https://github.com/kasahart/wandas/issues/744) |

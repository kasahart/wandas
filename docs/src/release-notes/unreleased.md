# Unreleased changes

Changes after [Wandas 0.15.0](v0.15.0.md).

0.15.0以降の変更です。

## Added / 追加

- Python 3.15 is supported and tested in CI on Ubuntu
  ([#735](https://github.com/kasahart/wandas/issues/735)). h5py, which the
  `io` extra uses for `.wdf` files, publishes no Python 3.15 wheel yet, so on
  3.15 `pip install "wandas[io]"` builds h5py from source and needs the HDF5
  library (for example `libhdf5-dev` on Ubuntu). The other extras install from
  wheels; `effects` has no wheel for Intel macOS on 3.15 because numba has none.
  Python 3.15に対応し、CIのUbuntuで検証するようになりました
  （[#735](https://github.com/kasahart/wandas/issues/735)）。`io` extraが`.wdf`
  ファイルに使うh5pyはまだPython 3.15のwheelを公開していないため、3.15で
  `pip install "wandas[io]"`はh5pyをソースからビルドし、HDF5ライブラリ（Ubuntuなら
  `libhdf5-dev`など）が必要です。ほかのextraはwheelで入ります。ただし`effects`は、
  numbaにwheelがないためIntel macOSの3.15では入りません。

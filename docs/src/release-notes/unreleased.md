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

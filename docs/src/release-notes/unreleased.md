# Unreleased changes

Changes after [Wandas 0.17.0](v0.17.0.md).

0.17.0以降の変更です。

## Added / 追加

- `ChannelFrameDataset.average_spectrum()` returns the power average of the
  spectra of every recording in a dataset.
  `ChannelFrameDataset.average_spectrum()`が、データセットの全録音のスペクトルをパワーで
  平均して返します。
- `provenance()` on every Frame returns a JSON-safe record of the inputs, the
  settings that were used, defaults included, and the versions of Wandas, NumPy and
  SciPy. `hash_files=True` adds the SHA-256 of the input files. Recipes and
  `operation_history` are unchanged.
  すべてのFrameの`provenance()`が、入力、使われた設定（省略した既定値を含む）、Wandas・NumPy・
  SciPyの版をJSONにできる記録として返します。`hash_files=True`で入力ファイルのSHA-256も加わります。
  Recipeと`operation_history`は変わりません。
- `band_stop_filter(low_cutoff, high_cutoff, order=4)` removes one frequency band.
  It is built like `band_pass_filter()`: no delay, and -6 dB at each cutoff. The
  scikit-learn adapter is `BandStopFilter`.
  `band_stop_filter(low_cutoff, high_cutoff, order=4)`が、1つの周波数帯域を取り除きます。
  作りは`band_pass_filter()`と同じで、遅れはなく、両端の周波数で-6 dBです。scikit-learn用は
  `BandStopFilter`です。
- `magnitude_response(frequencies)` on the high-pass, low-pass, band-pass and
  band-stop operations returns the gain of the filter that is applied, forward and
  backward passes together: 0.5 (-6 dB) at a cutoff. For example,
  `wandas.processing.filters.LowPassFilter(48_000, cutoff=1_000).magnitude_response([100, 1_000])`.
  ハイパス、ローパス、バンドパス、バンドストップの各操作の`magnitude_response(frequencies)`が、
  実際にかかるフィルタの倍率を返します。前向きと後ろ向きの2回分を合わせた値で、カットオフ
  周波数で0.5（-6 dB）です。

## Changed / 変更

- `resampling()` takes the ratio of measured rates, such as 44100.12345 Hz to
  48000 Hz, to 8 significant digits. That needs about 40 MB instead of 3.7 GB for
  5 minutes of one channel, and 2 s instead of 18 s. The time shifts by at most
  36 µs in an hour; the clock of a precise recorder (0.2 ppm) is off by 720 µs.
  Rates that are almost equal, such as 48000.12 Hz to 48000 Hz, need 140 MB
  instead of 2.6 GB, but about 20 s instead of 12 s. Results between whole-hertz rates up
  to 65,536 Hz, and between other rates with a simple ratio such as 96 or 192 kHz
  to 44.1 kHz, are identical.
  `resampling()`が、44100.12345 Hzから48000 Hzのような実測の周波数の比を、有効数字8桁で
  扱うようになりました。5分・1チャンネルで、メモリは3.7 GBから約40 MBに、時間は18秒から2秒に
  なります。時刻のずれは1時間で最大36 µsで、高精度な録音機の時計の誤差（0.2 ppmで720 µs）より
  小さい値です。48000.12 Hzから48000 Hzのようにほとんど同じ周波数では、メモリは2.6 GBから
  140 MBに減りますが、時間は12秒から約20秒に延びます。65,536 Hzまでの整数の周波数どうしと、
  96や192 kHzから44.1 kHzのように簡単な比になる周波数どうしの結果は、まったく同じです。
- The sampling rate of a CSV file is the one with the fewest decimals, whole hertz
  first, that gives the times to their printed digits. 48 kHz times printed with
  5 decimals now read as 48000 Hz instead of 47999.996 Hz, so the recording can be
  added to one of 48 kHz. Equal intervals keep their own rate, now free of the
  rounding of large start times (relative 1e-12).
  CSVファイルのサンプリング周波数が、時刻の書かれた桁まで合う範囲で小数の桁が最も少ない値
  （整数のHzを優先）になりました。小数5桁で書かれた48 kHzの時刻は、47999.996 Hzではなく
  48000 Hzとして読まれるため、48 kHzの録音と足し合わせられます。間隔がすべて等しい時刻の周波数は変わりませんが、
  開始時刻が大きいときの丸め誤差（相対1e-12程度）がなくなります。

## Compatibility and migration / 互換性と移行

| Affected surface or artifact | Classification | Deprecation start | Replacement or migration | Removal/change version | Exception reason and decision link |
| --- | --- | --- | --- | --- | --- |
| `resampling()` between rates without a simple ratio and results computed from it, the `wandas.audio.resampling` Recipe node | Stable / Serialized, numeric change with a new operation version (3) | None | Compute both sides of a comparison with the same Wandas version; a Recipe saved before replays the longer ratio | Next release | Digits beyond the precision of a clock cost gigabytes [#805](https://github.com/kasahart/wandas/issues/805) |
| `loudness_zwtv()` and `sharpness_din()` of recordings above 48 kHz with such a rate, and their Recipe nodes | Stable / Serialized, numeric change with a new operation version (4) | None | None; Recipes saved before replay the longer ratio | Next release | They resample to 48 kHz first [#805](https://github.com/kasahart/wandas/issues/805) |
| `sampling_rate` of CSV files with rounded times, and results computed from it | Stable, numeric change | None | Read the file again; compute both sides of a comparison with the same Wandas version | Next release | The digits beyond the printed times had no meaning [#817](https://github.com/kasahart/wandas/issues/817) |

| 対象 | 分類 | 非推奨の開始 | 置き換え・移行 | 変更version | 例外の理由と判断 |
| --- | --- | --- | --- | --- | --- |
| 簡単な比にならない周波数どうしの`resampling()`とその後の計算結果、Recipeノード`wandas.audio.resampling` | Stable / Serialized、操作のversionを3に上げた数値の変更 | なし | 比べる結果は同じ版のWandasで計算する。保存済みのRecipeは元の比で再生される | 次のリリース | 時計の精度より細かい桁のために数GBのメモリを使っていたため [#805](https://github.com/kasahart/wandas/issues/805) |
| 48 kHzを超えるそのような周波数の録音の`loudness_zwtv()`と`sharpness_din()`、およびそのRecipeノード | Stable / Serialized、操作のversionを4に上げた数値の変更 | なし | 対応不要。保存済みのRecipeは元の比で再生される | 次のリリース | 先に48 kHzへリサンプリングするため [#805](https://github.com/kasahart/wandas/issues/805) |
| 時刻が丸められたCSVファイルの`sampling_rate`とその後の計算結果 | Stable、数値の変更 | なし | ファイルを読み直す。比べる結果は同じ版のWandasで計算する | 次のリリース | 書かれた時刻より細かい桁には意味がなかったため [#817](https://github.com/kasahart/wandas/issues/817) |

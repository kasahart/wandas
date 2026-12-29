# Unreleased changes

Changes after [Wandas 0.17.0](v0.17.0.md).

0.17.0以降の変更です。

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

## Compatibility and migration / 互換性と移行

| Affected surface or artifact | Classification | Deprecation start | Replacement or migration | Removal/change version | Exception reason and decision link |
| --- | --- | --- | --- | --- | --- |
| `resampling()` between rates without a simple ratio and results computed from it, the `wandas.audio.resampling` Recipe node | Stable / Serialized, numeric change with a new operation version (3) | None | Compute both sides of a comparison with the same Wandas version; a Recipe saved before replays the longer ratio | Next release | Digits beyond the precision of a clock cost gigabytes [#805](https://github.com/kasahart/wandas/issues/805) |
| `loudness_zwtv()` and `sharpness_din()` of recordings above 48 kHz with such a rate, and their Recipe nodes | Stable / Serialized, numeric change with a new operation version (4) | None | None; Recipes saved before replay the longer ratio | Next release | They resample to 48 kHz first [#805](https://github.com/kasahart/wandas/issues/805) |

| 対象 | 分類 | 非推奨の開始 | 置き換え・移行 | 変更version | 例外の理由と判断 |
| --- | --- | --- | --- | --- | --- |
| 簡単な比にならない周波数どうしの`resampling()`とその後の計算結果、Recipeノード`wandas.audio.resampling` | Stable / Serialized、操作のversionを3に上げた数値の変更 | なし | 比べる結果は同じ版のWandasで計算する。保存済みのRecipeは元の比で再生される | 次のリリース | 時計の精度より細かい桁のために数GBのメモリを使っていたため [#805](https://github.com/kasahart/wandas/issues/805) |
| 48 kHzを超えるそのような周波数の録音の`loudness_zwtv()`と`sharpness_din()`、およびそのRecipeノード | Stable / Serialized、操作のversionを4に上げた数値の変更 | なし | 対応不要。保存済みのRecipeは元の比で再生される | 次のリリース | 先に48 kHzへリサンプリングするため [#805](https://github.com/kasahart/wandas/issues/805) |

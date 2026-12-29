# Unreleased changes

Changes after [Wandas 0.17.0](v0.17.0.md).

0.17.0以降の変更です。

## Changed / 変更

- `resampling()` between rates without a simple ratio, such as a measured
  44100.12345 Hz to 48000 Hz, needs about 40 MB instead of 3.9 GB for 10 s of one
  channel, and 0.9 s instead of 11 s. Rates that differ by half a hertz, such as
  44100.5 Hz, change in the same way; there, 5 minutes take 22 s instead of 8 s.
  The filter is the same, so results move only by rounding (-268 dB in float64).
  Between common rates, results are identical.
  44100.12345 Hzから48000 Hzのように、簡単な比にならない周波数どうしの`resampling()`に必要な
  メモリが、10秒・1チャンネルで約3.9 GBから約40 MBに、時間が約11秒から約0.9秒に
  なりました。44100.5 Hzのように0.5 Hzだけずれた周波数も同じ方法に変わり、こちらは5分の録音で
  約8秒から約22秒に延びます。フィルタは同じなので、結果の変化は丸めの分
  （float64で-268 dB）だけです。よく使う周波数どうしの結果は、まったく同じです。

## Compatibility and migration / 互換性と移行

| Affected surface or artifact | Classification | Deprecation start | Replacement or migration | Removal/change version | Exception reason and decision link |
| --- | --- | --- | --- | --- | --- |
| `resampling()` between rates without a simple ratio and results computed from it, also when a saved Recipe replays them (`wandas.audio.resampling` stays at version 2) | Stable / Serialized, rounding-level numeric change | None | None; compare such results with a tolerance (about 1e-6 of the largest sample in float32, 1e-12 in float64) | Next release | The filter is the same, and replaying the old rounding would need gigabytes again [#805](https://github.com/kasahart/wandas/issues/805) |

| 対象 | 分類 | 非推奨の開始 | 置き換え・移行 | 変更version | 例外の理由と判断 |
| --- | --- | --- | --- | --- | --- |
| 簡単な比にならない周波数どうしの`resampling()`とその後の計算結果。保存済みのRecipeで再生したときも含む（`wandas.audio.resampling`はversion 2のまま） | Stable / Serialized、丸めの範囲の数値の変更 | なし | 対応不要。結果を比べるときは許容差を付ける（最大のサンプルに対しfloat32で約1e-6、float64で約1e-12） | 次のリリース | フィルタは同じで、元の丸めを再生するには再び数GBのメモリが要るため [#805](https://github.com/kasahart/wandas/issues/805) |

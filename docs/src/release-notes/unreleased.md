# Unreleased changes

Changes after [Wandas 0.16.0](v0.16.0.md).

0.16.0以降の変更です。

## Fixed / 修正

- `read()` of a CSV whose time column gives no sampling rate says why, with the
  column, its first values and the remedy: another delimiter, a decimal comma,
  dates, a row of units, or no time column. Every case reported `Invalid
  sampling_rate, Got: 0.0 Hz`. `CSVFileReader.get_file_info()` raises this
  `ValueError` instead of returning a rate of 0.
  時間列からサンプリング周波数を求められないCSVを`read()`したとき、列名・先頭の値・対処
  とともに原因を示すようになりました（区切り文字の違い、小数点のカンマ、日時、単位の行、
  時間列なし）。これまではどの場合も`Invalid sampling_rate, Got: 0.0 Hz`でした。
  `CSVFileReader.get_file_info()`は、0を返す代わりにこの`ValueError`を送出します。
- `read(path, file_type=...)` uses `file_type` for local files too, so
  `read("log.txt", file_type="csv")` works. The error for an unknown format
  lists the supported formats.
  `read(path, file_type=...)`が、手元のファイルでも`file_type`に従うようになりました。
  `read("log.txt", file_type="csv")`で読めます。未対応の形式のエラーは、対応する形式の一
  覧を示します。

# Unreleased changes

Changes after [Wandas 0.16.0](v0.16.0.md).

0.16.0以降の変更です。

## Added / 追加

- Printing a Frame or a dataset shows what it holds, on one line and without
  computing samples, instead of a memory address:
  `ChannelFrame(channels=[left [Pa], right [Pa]], sampling_rate=48000 Hz, shape=(2, 480000))`.
  Every Frame type now has `info()`; `NOctFrame.info()` and others raised
  `AttributeError`.
  Frameやdatasetを表示すると、メモリ番地の代わりに中身が1行で分かるようになりました。
  サンプルは計算しません。また、すべての種類のFrameで`info()`が使えます。これまで
  `NOctFrame`などでは`AttributeError`でした。
- `read()` of a CSV file takes `encoding=` (for example `"cp932"` for Shift_JIS)
  and `ch_units=`, and reads time columns with dates or clock times. Such a Frame
  starts at 0 s. Dates whose day and month can be read either way are refused
  when the two readings give different intervals, and so are years of two digits
  and clock times that have neither a date nor seconds.
  CSVの`read()`に`encoding=`（Shift_JISなら`"cp932"`など）と`ch_units=`を追加し、日付や
  時刻の時間列も読めるようにしました。このときFrameは0秒から始まります。日と月の
  どちらとも読める日付は、間隔が変わるときにエラーになります。2桁の年と、日付も秒もない
  時刻もエラーになります。

- `select_pair()` of the pairwise results (`transfer_function()`, `coherence()`,
  `csd()`, `cross_correlation()`) takes channel labels, as in
  `H.select_pair("acc", "force")`. A label that several channels have is refused,
  and the error lists the channels. A channel ID such as `c1` still goes first, with
  a warning when another channel has that label.
  ペアの結果（`transfer_function()`・`coherence()`・`csd()`・`cross_correlation()`）の
  `select_pair()`が、`H.select_pair("acc", "force")`のようにチャンネルのラベルを受け付けます。
  同じラベルのチャンネルが複数あるときはエラーになり、チャンネルの一覧を示します。`c1`のような
  チャンネルのIDはこれまでどおり優先し、別のチャンネルがそのラベルを持つときは警告します。

## Changed / 変更

- `resampling()` lets almost nothing fold back. Of a tone at 1.05 of the new
  Nyquist frequency, -106 dB remains instead of -12 dB, and frequencies up to 0.90
  of it keep their level (they lost up to 0.66 dB). Between the two the level falls
  faster: -28 dB instead of -4 dB at 0.98. All resampled values change a little;
  length and timing stay. It takes about 0.1 s instead of 0.01 s for 20 s of one
  channel. Time-varying loudness and sharpness of recordings above 48 kHz move by
  0.2 % or less; only the short peak at the start of a recording that begins
  in the middle of a sound with nothing below about 13 kHz moves more (0.34 to
  0.49 sone for 22 kHz at 70 dB). A fade of 2 ms removes that peak with either filter.
  Recipes saved before replay all of these with the old filter.
  `resampling()`で折り返しがほとんど残らなくなりました。新しいナイキスト周波数の1.05倍の
  音は、これまでの-12 dBに対して-106 dBになります。0.90倍までの音は大きさが変わりません
  （これまでは最大0.66 dB下がっていました）。その間では急に下がり、0.98倍で-4 dBから
  -28 dBになります。リサンプリングした値はすべて少し変わりますが、長さと時刻は同じです。
  20秒・1チャンネルの計算は約0.01秒から0.1秒になります。48 kHzを超える録音の時間変化
  ラウドネスとシャープネスの変化は0.2%以下です。
  約13 kHzより高い音だけがすでに鳴っているところから始まる録音では、先頭の短い山だけが
  もっと動きます（70 dBの22 kHzで0.34から0.49 sone）。2 msのフェードをかけると、
  どちらのフィルタでもこの山はなくなります。
  保存済みのRecipeは、どれも元のフィルタで再生されます。
- Python 3.11 or later is supported. Python 3.10 reached its end of life in
  October 2026 and is no longer officially supported, but Wandas still installs and
  its tests still run there. Security fixes of some dependencies, such as Pillow,
  need Python 3.11, so move to a newer Python when you can.
  対応するPythonは3.11以上になりました。Python 3.10は2026年10月にサポートが終わったため、
  正式な対応からは外しましたが、これまでどおり入れて使え、テストも続けています。
  Pillowなど一部の依存ライブラリのセキュリティ修正はPython 3.11以上にしか届かないので、
  できるときに新しいPythonへ移ってください。
- Wandas needs SciPy 1.15.0 and Dask 2025.4.1 or later (before: 1.13.0 and
  2024.8.0). With SciPy 1.13 and 1.14, `resampling()` returned silence for integer
  samples and `istft()` failed for windows shorter than `n_fft`. Files read with
  `read()` are floating point and were not affected by the first. With older Dask,
  the array of a cached one-channel frame could not be written to. `pip` updates
  both packages when it installs Wandas.
  SciPy 1.15.0以上とDask 2025.4.1以上が必要になりました（これまでは1.13.0と2024.8.0）。
  SciPy 1.13と1.14では、整数のサンプルの`resampling()`が無音になり、`n_fft`より短い窓の
  `istft()`が失敗していました。`read()`で読んだファイルは浮動小数点なので、前者の影響は
  受けません。古いDaskでは、`cache()`した1チャンネルのFrameの配列に書き込めませんでした。
  Wandasを入れるときに、`pip`が両方を更新します。
- `trim()` and time slices that directly follow `read()` decode only the
  selected range, so `read(path).trim(600, 610)` costs the same as
  `read(path, start=600, end=610)`. For 10 s of a 20-minute, 4-channel WAV, the
  memory falls from about 3.3 GB to 32 MB. The values are the same. This covers
  uncompressed files and FLAC, also after a channel selection, a calibration or
  a new label, and datasets. MP3, Ogg and CSV files are still read whole.
  `read()`の直後の`trim()`と時間方向のスライスが、選んだ範囲だけを読むようになり、
  `read(path).trim(600, 610)`が`read(path, start=600, end=610)`と同じ軽さになりました。
  20分・4チャンネルのWAVから10秒を切り出すとき、メモリは約3.3 GBから32 MBに減ります。
  値は変わりません。対象は非圧縮のファイルとFLACで、チャンネルの選択・校正・ラベルの
  変更の後や、datasetでも効きます。MP3・Ogg・CSVはこれまでどおり全体を読みます。
- `noct_synthesis()` warns when the lowest bands are narrower than the frequency
  resolution (`sampling_rate / win_length`), where the levels can be wrong by many
  dB, and names the `n_fft` and the lowest band to use. The values are the same.
  `noct_synthesis()`が、最も低い帯域の幅が周波数の分解能（`sampling_rate / win_length`）
  より狭いときに警告し、必要な`n_fft`と使える最も低い帯域を示します。このような帯域の
  レベルは何dBもずれることがあります。値は変わりません。
- The sound-quality metrics (`loudness_*`, `roughness_*`, `sharpness_*`) warn when
  a channel is not in Pa, for example an audio file read without calibration.
  They take the samples as sound pressure in Pa. The values are the same.
  音質指標（`loudness_*`・`roughness_*`・`sharpness_*`）が、単位がPaでないチャンネル
  （校正していない音声ファイルなど）で警告するようになりました。これらはサンプルを
  Paの音圧として計算します。値は変わりません。
- `coherence()` warns when the signal holds only one segment, where the result is
  1 at every frequency for any two signals. `welch()`, `csd()`, `coherence()` and
  `transfer_function()` raise at the call for a signal that is too short, and the
  message names `n_fft` and the length of the signal instead of SciPy's `noverlap`.
  `coherence()`が、信号に区間が1つしか入らないときに警告します。このときはどんな2つの
  信号でも全周波数で1になります。信号が短すぎるとき、`welch()`・`csd()`・`coherence()`・
  `transfer_function()`は呼び出した時点でエラーになり、SciPyの`noverlap`ではなく
  `n_fft`と信号の長さを示します。

## Fixed / 修正

- `plot()` accepts Matplotlib's short names such as `lw`, `c` and `ls`, which it
  ignored without a word. `plot()` and `describe()` warn about names that have no
  effect, such as a misspelled `xlmi`. A short name together with its long name
  (`lw=5, linewidth=2`) is a `TypeError`, as in Matplotlib.
  `plot()`が、これまで黙って無視していたMatplotlibの短い名前（`lw`・`c`・`ls`など）を
  受け付けます。`plot()`と`describe()`は、`xlmi`のような書き間違いなど、効果のない
  名前を警告します。短い名前と長い名前を同時に渡すと（`lw=5, linewidth=2`）、
  Matplotlibと同じく`TypeError`になります。
- `noct_spectrum()` without `fmax` works below about 45 kHz. It used 20 kHz at
  every rate, so a 44.1 kHz recording failed when it was computed. It now stops
  at the highest band the rate allows (16 kHz at 44.1 kHz), and a Recipe records
  the value. An `fmax` that is too high raises at the call and names the highest
  usable value. Results that were computed before stay the same.
  `fmax`を省いた`noct_spectrum()`が、約45 kHz未満のサンプリング周波数でも動くように
  なりました。これまでは常に20 kHzを使い、44.1 kHzの録音では計算時に失敗していました。
  今後は扱える最も高い帯域（44.1 kHzなら16 kHz）で止まり、Recipeにもその値が残ります。
  高すぎる`fmax`は呼び出した時点でエラーになり、使える最大値を示します。これまで計算
  できていた結果は変わりません。
- `read()` of a CSV file honours the unit ms or µs at the end of the time
  column's name, as in `time[ms]`, `Time (us)` or `t_ms`. Such times were taken
  for seconds, so **every frequency was 1,000 or 1,000,000 times too low**. Read
  these files again. Other names mean seconds, as before.
  CSVの`read()`が、時間列の名前の末尾にある単位msとµsに従うようになりました
  （`time[ms]`、`Time (us)`、`t_ms`、`時間（ms）`、`時間 [ミリ秒]`など）。これまでは秒とみなしていたため、**周波数が
  1,000分の1または1,000,000分の1**になっていました。該当するファイルは読み直して
  ください。ほかの名前は、これまでどおり秒です。
- `read()` of a CSV whose time column gives no sampling rate says why, with the
  column, its first values and the remedy: another delimiter, a decimal comma,
  a row of units, or no time column. Every case reported `Invalid
  sampling_rate, Got: 0.0 Hz`. `CSVFileReader.get_file_info()` raises this
  `ValueError` instead of returning a rate of 0.
  時間列からサンプリング周波数を求められないCSVを`read()`したとき、列名・先頭の値・対処
  とともに原因を示すようになりました（区切り文字の違い、小数点のカンマ、単位の行、
  時間列なし）。これまではどの場合も`Invalid sampling_rate, Got: 0.0 Hz`でした。
  `CSVFileReader.get_file_info()`は、0を返す代わりにこの`ValueError`を送出します。
- `read(path, file_type=...)` uses `file_type` for local files too, so
  `read("log.txt", file_type="csv")` works. The error for an unknown format
  lists the supported formats.
  `read(path, file_type=...)`が、手元のファイルでも`file_type`に従うようになりました。
  `read("log.txt", file_type="csv")`で読めます。未対応の形式のエラーは、対応する形式の一
  覧を示します。

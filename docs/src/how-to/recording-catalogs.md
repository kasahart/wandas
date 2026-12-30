# Use a File List or Recording Catalog

When you already know which recordings to process, pass their paths or a table
directly to a Dataset. You can select by metadata before opening audio files,
then reuse the existing lazy processing methods.

対象の音源が既に分かっている場合は、パス一覧や表をDatasetへ直接渡せます。
音声ファイルを開く前にmetadataで対象を選び、既存の遅延処理を使います。

## Start from selected paths / 選択済みパスから始める

```python
import wandas as wd

dataset = wd.from_files(["root_a/001.wav", "root_b/001.wav"])
frame = dataset[1]
if frame is not None:
    samples = frame.data
```

Construction keeps your order and repeated paths. It does not discover files,
sort, deduplicate, or merge distinct paths by basename. Relative paths are fixed against the
construction-time working directory; use `base_dir="/data"` for an explicit base.
A same-named recording in another folder remains a distinct item.

構築時は入力順と重複パスを保持し、フォルダ探索・ソート・重複除去やbasenameによる別パスの統合は行いません。
相対パスは構築時の作業ディレクトリを基準に固定し、`base_dir`で基準を指定できます。

String indexing still searches by basename: `dataset["001.wav"]` delegates to
`get_all_by_label()` and attempts to load every matching item, returning a list
of successful Frames. For WAV files this inspects headers; decoding samples
remains deferred. Use an integer index or metadata `select()` to choose an
observation without loading all same-named matches.

文字列indexの`dataset["001.wav"]`は既存のbasename検索です。`get_all_by_label()`へ委譲し、
同名の全項目の読込を試み、成功したFrameのリストを返します。WAVはheaderを確認し、sampleの
decodeは遅延されます。同名の全候補をロードせず観測を選ぶには、整数indexやmetadataの`select()`を使います。

Use `from_folder()` when Wandas should discover a folder for you. Its existing
sorting, extension filtering, recursive search, and path metadata rules are unchanged.

## Select by attributes in a table / 表の属性で対象を選ぶ

```python
import pandas as pd
import wandas as wd

table = pd.DataFrame({
    "audio_file": ["fan/001.wav", "fan/001.wav", "pump/001.wav"],
    "condition": ["normal", "changed", "normal"],
    "trial": [1, 2, 3],
})
dataset = wd.from_table(table, path_column="audio_file", base_dir="/data")
selected = dataset.select(condition="changed").trim(0, 5)
frame = selected[0]
if frame is not None:
    trial = frame.metadata["trial"]  # 2, retained through the transform
    samples = frame.data
```

Name the source column explicitly. All other columns become metadata unless you
specify `metadata_columns=["condition", "trial"]`. One row is one observation:
two rows can use the same file with different attributes. DataFrame index values
are not implicit identifiers, and repeated sources do not gain a shared cache.

音源列は`path_column`で明示します。それ以外の列をmetadataにし、`metadata_columns`で
限定できます。同じ音源を使う異なる観測行も保持し、DataFrameのindexを暗黙のIDにしません。

DataFrame basic scalar types are retained and missing values become `None`.
Convert datetimes, complex/object values, or infinities explicitly, or exclude
those columns. Empty strings remain empty strings. Duplicate/non-string column
names and the reserved metadata column `_source_file` are rejected; rename or
exclude the reserved column. Source paths cannot be missing or blank.
The Dataset snapshots metadata; editing the input table or an obtained
`frame.metadata` dictionary does not change its observations.

## Read a CSV catalog / CSVカタログを読む

For a UTF-8 (optionally BOM-prefixed), comma-separated catalog containing paths
and attributes:

```python
dataset = wd.from_table("catalog.csv", path_column="audio_file")
```

CSV audio paths default to the CSV file's parent directory. `base_dir` changes
only the audio path base, not where the CSV itself is opened. DataFrames default
to construction-time cwd; if you load the CSV yourself with pandas, supply its
parent explicitly when that is the intended base.

CSV内の相対音声パスはCSVの親ディレクトリが既定の基準です。`base_dir`は音声パスの
基準だけを変え、CSV自身の場所は変えません。DataFrameは構築時の作業ディレクトリが
既定の基準です。

CSV metadata stays strings, preserving values such as `001` and empty cells.
For typed metadata, prepare a DataFrame with explicit conversions. This catalog
reader differs from `wd.read("signal.csv")`, which reads sampled signal values.
The [Dataset API reference](../api/utils.md) defines the complete input contract.

## Cut out events across recordings / 複数の録音からイベントを切り出す

Impact tests often keep one file per measurement point or run.
`trigger()` on a Dataset runs `ChannelFrame.trigger()` on every recording and
returns one Dataset of all hits:

```python
import pandas as pd
import wandas as wd

table = pd.DataFrame({"audio": ["p1.wav", "p2.wav"], "point": ["A", "B"]})
hits = wd.from_table(table, path_column="audio").trigger(
    10.0, duration=1.0, pre=0.01, channel="force"
)
first_hits = hits.select(trigger_index=0)
hit = hits[0]
if hit is not None:
    point, time = hit.metadata["point"], hit.metadata["trigger_time"]
```

Each hit keeps its recording's metadata and adds `trigger_index` (the event ID
within that recording) and `trigger_time` (seconds from the start of the recording
as it is in this Dataset, so after `trim()` it is counted from the trim start;
each hit's `source_time_offset` still gives its position in the file).
The number of hits is known only after detection, so this call reads the
trigger channel of every recording; unlike other Dataset transforms it is not
lazy per item. The hits themselves stay lazy time slices. A recording that
failed to load or transform contributes no hits and is named in a warning, as
is the recording of an event that does not fit inside it; an error from the
trigger itself, such as an unknown channel label, is raised.

打撃試験では計測点や試行ごとに1ファイルになることがよくあります。Datasetの`trigger()`は
全録音に`ChannelFrame.trigger()`を行い、全ヒットを1つのDatasetで返します。各ヒットは元の録音の
metadataに`trigger_index`（録音内のイベントID）と`trigger_time`（このDatasetでの録音先頭からの秒。`trim()`後はtrimの開始点から数え、ファイル上の位置は各ヒットの`source_time_offset`が示します）を加えて持ちます。
ヒット数は検出するまで分からないため、この呼び出しは全録音のトリガーチャンネルを読み込みます。
他のDataset変換と違い項目ごとの遅延にはなりませんが、切り出した区間は遅延のままです。
読込や変換に失敗した録音はヒットを出さず警告に示され、録音に収まらないイベントの警告にも録音が示されます。未知のチャンネル名などトリガー自体のエラーは例外になります。

## Average the spectra of one condition / 同じ条件の録音のスペクトルを平均する

`average_spectrum()` analyses every recording with `ChannelFrame.welch()` and
returns one spectrum, averaged by power:

```python
import pandas as pd
import wandas as wd

table = pd.DataFrame({"audio": ["reference.wav", "motor.wav"], "condition": ["before", "after"]})
runs = wd.from_table(table, path_column="audio")
before = runs.select(condition="before").average_spectrum()
after = runs.select(condition="after").average_spectrum()
```

Power here means the squared amplitude. The mean of the amplitudes or of the
decibel values is lower whenever the recordings differ in level: when one of three
recordings is 12 dB louder, by 1.8 dB and 3.7 dB. Every recording has the same
weight, whatever its length. A recording that cannot be read, that is shorter than
the analysis window, or that differs in sampling rate, channel labels, units, dB
references or level kinds, is an error.

`average_spectrum()`は各録音を`ChannelFrame.welch()`で分析し、パワー（振幅の2乗）で平均した
1つのスペクトルを返します。振幅やdB値をそのまま平均すると、録音ごとにレベルが違うときに低い値になります。
3本のうち1本が12 dB大きい場合、それぞれ1.8 dBと3.7 dB低くなります。長さに関係なく、どの録音も
同じ重みです。読めない録音、分析窓より短い録音や、サンプリング周波数、チャンネル名、単位、dBの基準、レベルの種類が違う録音が
あるときはエラーになります。

## Keep sources available until computation / 計算まで音源を保持する

Construction, metadata summaries, `select()`, and `sample()` do not open audio
sources. Reading the catalog itself is separate from reading its audio files.
Item access constructs and caches the Frame, including header inspection; sample
decoding of WAV samples is deferred until materialization such as `frame.data`.
For sampled-signal CSV sources, item access eagerly parses the complete signal
table to infer its shape and rate. A malformed signal CSV fails at that stage
and caches `None`; its Dask sample graph parses the file again at materialization.
This source-format behavior is distinct from parsing the input catalog CSV.

信号CSVを音源項目として渡した場合は、項目アクセス時に形状・サンプリング周波数の
取得のため信号表全体をparseします。この段階の失敗は`None`としてキャッシュされ、
Daskの実体化時に再parseします。入力カタログCSVの読込とは別の処理です。

A missing or broken recording stays in the collection. A Frame construction or
transform failure is logged and cached as `None`; access to other items continues.
A failure during later Dask computation raises at that boundary instead. Files
must remain available until computation finishes: returning a Frame does not
mean its file has already been read. Keep any temporary directory alive through
materialization. These APIs do not own, fingerprint, or persist your source files.

音源の欠落・破損で行を削除せず、Frame生成失敗は既存契約のログと`None`で扱います。
後のDask計算中の失敗は計算時に例外になります。Frameを取得しても音声読込が完了したとは
限らないため、テンポラリディレクトリを含め、計算終了まで元ファイルを保持してください。

This release adds local file-list and DataFrame/CSV inputs. URL, bytes, stream,
browser-handle collections and asynchronous loaders are outside this feature. Individual URL/bytes reads remain available via `read()`.
Collections retain metadata and attempted Frame caches in memory; selecting first
controls decoded audio volume but does not promise constant-memory catalogs.

Subset initialization copies metadata only for selected items, including nested
values, while preserving input order and independent snapshots. `select()` still
scans metadata across the collection to match criteria; this is not constant-time
selection. `sample()` also avoids constructing unselected item snapshots.

subset生成では選択項目のmetadataだけをネスト値も含めてコピーします。元の順序と
独立snapshotを保持しますが、`select()`の条件照合は全件走査のままです。

Relative paths are anchored without collapsing `..` before filesystem access,
preserving the native OS interpretation (Win32 and POSIX differ for parent
segments following directory symlinks).
The Dataset captures the path, not a file identity: later symlink retargeting can
change the source used by a deferred read, just as replacing the source file can.
NumPy floating metadata is converted to Python `float` precision/range; values
outside the finite Python-float range must be converted or excluded explicitly.

相対pathはsymlinkを辿る前に`..`を潰さず保持します。pathの固定はファイル内容や
symlink対象の固定ではありません。NumPy浮動小数metadataはPython `float`の
精度・範囲に変換し、有限値として表せない値は事前変換または除外が必要です。

# Contributing to Wandas / Wandasプロジェクトへの貢献

Thank you for your interest in contributing to the Wandas project.
Wandasプロジェクトへの貢献に興味を持っていただきありがとうございます。

## Development Environment Setup / 開発環境のセットアップ

This project uses `uv` for package management.
このプロジェクトではパッケージ管理に `uv` を使用しています。

1. Clone the repository.
   リポジトリをクローンします。
2. Install dependencies:
   依存関係をインストールします:

  ```bash
  uv sync --frozen --all-groups --extra io --extra effects --extra marimo --extra psychoacoustic
  ```

   If your environment was synced without `--extra marimo`, run this command again:
   the `ty` pre-commit hook and `uv run ty check` now also check `learning-path`, which imports `marimo`.
   `--extra marimo` なしで作成した環境では、上のコマンドを再実行してください。
   `ty` の pre-commit hook と `uv run ty check` は `marimo` を import する `learning-path` も検査します。

`[project.dependencies]` in `pyproject.toml` lists only packages that the core
library under `wandas/` imports; anything else belongs in an optional extra or a
dependency group.
`pyproject.toml` の `[project.dependencies]` には、`wandas/` 以下の core library が
import する package だけを載せます。それ以外は optional extra か dependency group に
入れます。

The `effects` extra also names `numba`, which librosa needs, only to give it a
minimum. Without one, `uv` prefers the newest NumPy and goes back to numba 0.53.1,
which does not build on Python 3.12 and later.
`effects` extraに、librosaが使う`numba`も書いてあるのは、下限を付けるためだけです。下限がないと、
`uv`は最新のNumPyを優先してnumba 0.53.1まで戻り、Python 3.12以上ではビルドに失敗します。

## Branch Naming Policy / ブランチ命名ポリシー

The repository allows the following branch naming patterns. For normal contribution work, please create your branch with one of the prefixed patterns listed below.
このリポジトリでは以下のブランチ命名パターンを許可します。通常のコントリビューション作業では、以下のプレフィックス付きパターンのいずれかでブランチを作成してください。

- `main`
- `feat/*` - new features, for example `feat/add-plot-export`
  `feat/*` - 新機能追加。例: `feat/add-plot-export`
- `fix/*` - bug fixes, for example `fix/axis-label-bug`
  `fix/*` - バグ修正。例: `fix/axis-label-bug`
- `refactor/*` - internal refactors without intended behavior changes, for example `refactor/cleanup-fft-api`
  `refactor/*` - 意図した挙動変更を伴わない内部整理。例: `refactor/cleanup-fft-api`
- `chore/*` - maintenance work such as CI, tooling, or docs updates, for example `chore/update-ci`
  `chore/*` - CI、ツール、ドキュメント更新などの保守作業。例: `chore/update-ci`
- `release/vx.x.x` - the short-lived branch a version is published from, for example `release/v0.3.1`; see [Releasing a version](#releasing-a-version)
  `release/vx.x.x` - 版を公開するための短命ブランチ。例: `release/v0.3.1`。[版の公開](#releasing-a-version)を参照

`main` is the always-releasable base branch and should not be used as the working branch for regular changes.
`main` は常にリリース可能なベースブランチであり、通常の変更作業用ブランチとしては使用しないでください。

Examples: `feat/add-plot-export`, `fix/axis-label-bug`, `release/v0.3.1`
例: `feat/add-plot-export`、`fix/axis-label-bug`、`release/v0.3.1`

<a id="releasing-a-version"></a>

## Releasing a Version / 版の公開

A version is published from a short-lived branch, `release/vX.Y.Z`. Pull requests
keep merging into `main` meanwhile; there is no `develop` branch.
版は短い間だけ使う`release/vX.Y.Z`から公開します。その間も`main`への合併は続けます。
`develop`ブランチはありません。

A version of what is on `main`:
`main`にあるものを版にするとき:

1. Merge a pull request into `main` that sets the version in `pyproject.toml` and
   `uv.lock` and turns `docs/src/release-notes/unreleased.md` into the notes of
   the version. Later pull requests write in the emptied `unreleased.md`.
   `pyproject.toml`と`uv.lock`の版を上げ、`docs/src/release-notes/unreleased.md`を
   その版のrelease noteにするPRを`main`に合併します。以後のPRは空にした
   `unreleased.md`に書きます。
2. Make `release/vX.Y.Z` at that merge commit, and run Full Compatibility on it
   (`-f ref=release/vX.Y.Z`).
   その合併コミットから`release/vX.Y.Z`を作り、そのブランチでFull Compatibilityを
   実行します（`-f ref=release/vX.Y.Z`）。
3. What has to be fixed for this version is fixed on `main` first, with its line
   in the notes of this version. Then bring that commit over (`git cherry-pick -x`)
   in a pull request into the release branch, and run Full Compatibility again.
   Nothing else goes in.
   この版で直すものは先に`main`で直し、その版のrelease noteに書きます。次に、その
   コミットを`git cherry-pick -x`でrelease branchへ移すPRを出し、Full Compatibilityを
   もう一度実行します。ほかの変更は入れません。
4. Once the maintainer has decided to publish, create a new GitHub Release `vX.Y.Z`
   with the release branch, not `main`, as its target. Do not publish the draft
   that Release Drafter keeps: each merge sets its target back to `main`. The
   tag publishes to PyPI, so never push one as a trial.
   公開が決まったら、GitHub Release `vX.Y.Z`を、`main`ではなくrelease branchをtargetに
   して新しく作ります。Release Drafterの下書きは、合併のたびにtargetが`main`へ戻るので
   使いません。できたtagがPyPIへ公開するので、試しに打ってはいけません。
5. When `Deploy on Tag` is green, delete the branch. The tag keeps the commit.
   `Deploy on Tag`が緑になったらブランチを消します。コミットはtagに残ります。
6. In a pull request into `main`, save the Recipes that the version writes and the
   results it gives, from the package on PyPI:
   公開した版が書くRecipeと、その版の計算結果を、PyPIのpackageから保存し、`main`への
   PRに入れます:

   ```bash
   uv run python scripts/add_released_recipes.py X.Y.Z
   ```

   `tests/pipeline/test_released_recipes.py` replays them with the current code, and
   fails when neither the version before the newest release note nor a later one is
   saved. It tests separately that a Recipe loads and that it gives the same values: within 1e-6 dB
   for levels, and within 1e-9 of the largest value of the channel for the others.
   Never edit or replace saved results to make it pass. If a change is meant to reach
   saved Recipes, record it and ask the maintainer first.
   Keep a saved release for at least 12 months after it was published: the
   [compatibility policy](explanation/public-api-stability.md) promises that long for
   what these tests replay. When a route is added to the script, or saved releases are
   removed, update the table there. The versions from 0.9.0 to 0.19.0 that are not saved
   were run once for #846: for these routes they write no operation version that the
   saved 0.9.0, 0.11.0 and 0.19.0 do not, and they give the same values.
   `tests/pipeline/test_released_recipes.py`が今のコードでやり直します。最新のrelease noteの
   1つ前の版以降が1つも保存されていないときも失敗します。「読めること」と「同じ値になること」は別々に試験します。
   許容差は、レベルが1e-6 dB、ほかはチャンネルの最大値の1e-9倍です。試験を通すために、
   保存した結果を書き換えたり置き換えたりしてはいけません。保存済みのRecipeの結果を変えたい
   ときは、記録したうえで、先にメンテナーに確認してください。
   保存した版は、公開から少なくとも12か月は残します。[互換性方針](explanation/public-api-stability.md)が、
   この試験でやり直す範囲にその期間を約束しているためです。スクリプトに処理を足したときと、保存した版を
   外したときは、方針の表も直してください。0.9.0〜0.19.0のうち保存していない版は、#846で一度だけ
   実行して確かめました。これらの処理では、保存済みの0.9.0、0.11.0、0.19.0にない操作versionを書かず、同じ値になります。

An urgent fix of a published version, while `main` has changes that are not ready:
fix it on `main`, make `release/vX.Y.Z` from the tag of the published version, and
bring over the fix, the new version, and its release note in a pull request into
that branch. Run Full Compatibility on it and continue at step 4. Then bring the
release note to `main`, take its lines out of `unreleased.md`, and set the version
there too unless `main` is already ahead.
公開済みの版を急いで直すとき（`main`にまだ出せない変更があるとき）は、`main`で直し、
公開済みの版のtagから`release/vX.Y.Z`を作ります。そのブランチへのPRで、直し、新しい版の
番号、release noteを入れ、Full Compatibilityを実行して手順4へ進みます。公開したら
release noteを`main`にも入れ、その行を`unreleased.md`から外します。版の番号も、`main`の
ほうが進んでいなければ合わせます。

`Deploy on Tag` stops before it builds anything when the tag is not at the tip of
`release/vX.Y.Z` or `pyproject.toml` has another version there
(`scripts/check_release_tag.py`). A tag runs the workflow of its own commit, so a
branch made from v0.16.0 or older has no such check: bring over the commit that
added it (#799) too.
tagが`release/vX.Y.Z`の先端にないとき、またはそこの`pyproject.toml`の版が違うときは、
何も作らないうちに`Deploy on Tag`が止まります（`scripts/check_release_tag.py`）。tagで動くのはそのコミットの
workflowなので、v0.16.0以前のtagから作ったブランチにはこの検査がありません。検査を足した
コミット（#799）も一緒に移します。

## Running Tests / テストの実行

Tests are located in the `tests/` directory.
`tests/` ディレクトリにテストがあります。

The [component test specification](contributing/component-test-specification.md)
maps public contracts to existing assertions and records remaining gaps.
[コンポーネント別テスト仕様書](contributing/component-test-specification.md)に、
公開契約と既存の検証、および不足項目を整理しています。

- Preferred VS Code task:
  推奨 VS Code タスク:

  - `Run pytest`

- Run all tests (parallel with coverage):
  全テストの実行 (カバレッジ付き並列):

  ```bash
  uv run pytest -n auto --cov=wandas --cov-report=term-missing
  ```

## CI Validation Lanes / CI検証レーン

Pull requests and pushes to `main` use a representative fast lane; uncertain
changes select broader validation. PRと`main`へのpushでは代表的なfast laneを使い、
不確かな変更では検証範囲を広げます。

`Full Compatibility` runs Ubuntu and Windows on Python 3.11–3.14 and Ubuntu on
Python 3.15, plus lint, type checking, docs, core-only wheel smoke, and Pyodide.
`Full Compatibility`はUbuntu/WindowsのPython 3.11–3.14とUbuntuのPython 3.15、
lint、type check、docs、core-only wheel smoke、Pyodideを実行します。

Python 3.10 still installs, but is not officially supported: it has no classifier,
and security fixes of some dependencies need 3.11. `[tool.uv] environments` keeps it
out of `uv.lock`, so that those fixes can be locked. The `python-3-10-test` job of
`Full Compatibility` runs the test suite there with the newest dependencies that
3.10 can install, and type checking uses 3.10, the minimum in `requires-python`. If a
dependency breaks 3.10 for good, ask the maintainer before ending it. Development
itself needs 3.11 or later.
Python 3.10にも入りますが、正式な対応ではありません。classifierには載せず、一部の依存の
セキュリティ修正は3.11以上にしか届きません。その修正をlockできるように、
`[tool.uv] environments`で3.10を`uv.lock`から外しています。`Full Compatibility`の
`python-3-10-test`が、3.10に入る最新の依存でテスト一式を実行します。型チェックは
`requires-python`の下限の3.10で行います。依存の都合で3.10が動かなくなったときは、
やめる前にメンテナーに確認してください。開発には3.11以上が必要です。

h5py (the `io` extra) publishes no Python 3.15 wheel yet, so the Python 3.15
jobs in both lanes install `libhdf5-dev` and build h5py from source. Remove the
HDF5 step and add Windows / Python 3.15 once h5py ships `cp315` wheels.
h5py (`io` extra) にはまだPython 3.15のwheelがないため、両laneのPython 3.15 jobは
`libhdf5-dev`を入れてh5pyをソースからビルドします。h5pyが`cp315` wheelを出したら
HDF5のstepを外し、Windows / Python 3.15を追加します。

The jobs that test NumPy 1.26.4 install the oldest version that `pyproject.toml`
allows of every core dependency and of the `io` extra that has a minimum
(`scripts/minimum_requirements.py`), instead of the locked ones. When one of them
fails there, raise that minimum or support it, and say so in the release notes.
For a ref from before that script, Full Compatibility tests the NumPy minimum only.
NumPy 1.26.4を確認するjobは、lockした版ではなく、下限のある必須の依存と`io` extraについて
`pyproject.toml`が許すいちばん古い版を入れます（`scripts/minimum_requirements.py`）。
そこで失敗したら、下限を上げるかその版に対応し、リリースノートに書きます。
このスクリプトがない古いrefでは、Full CompatibilityはNumPyの下限だけを確認します。

Full Compatibility also gates releases, so it checks at least what the PR lane
checks: its docs job runs every step of the `ci.yml` docs job, both lanes'
wheel smoke runs `scripts/test_installation.py` (the script `cd.yml` runs), and
the Pages deploy uses the docs jobs' Python. `tests/test_ci_route.py` enforces
this. Full Compatibilityはreleaseのgateでもあるため、PR laneが確認する内容を
すべて確認します。docs jobは`ci.yml`のdocs jobの全stepを実行し、両laneのwheel
smokeは`cd.yml`と同じ`scripts/test_installation.py`を実行し、Pages deployはdocs
jobと同じPythonを使います。`tests/test_ci_route.py`がこれを確認します。

Run it manually from the repository root: リポジトリrootから手動実行します:

```bash
gh workflow run full-compatibility.yml \
  --repo kasahart/wandas \
  --ref main \
  -f ref=main
```

`CI Gate` is the stable required check for `main`; configure branch protection
to require it instead of a matrix job. `CI Gate`を`main`のstable required checkとし、
branch protectionではmatrix job名ではなくこれを必須に設定します。

Every step that syncs dependencies with uv in the CI, Full Compatibility, Operation Benchmark, and docs deployment workflows uses
`--locked`, so a stale `uv.lock` fails CI instead of being re-resolved.
CI、Full Compatibility、Operation Benchmark、docs deployのworkflowで uv により依存関係を同期する step はすべて`--locked`を付け、
古い`uv.lock`は再解決せずCIを失敗させます。

`Operation Benchmark` runs every Monday (and on demand) outside the PR lane. It
times commonly used operations with `scripts/operation_benchmark.py` on the
latest `v*` release tag and on `main`, alternating three rounds on one runner,
and writes the time ratio per operation to the job summary. It only reports and
never fails on a slowdown, because repeated runs of one revision on a shared
runner differ by up to about 20 %. `Operation Benchmark`はPR laneの外で毎週月曜
(と手動) に実行します。最新の`v*` release tagと`main`でよく使う処理の時間を
同じrunnerで交互に3回ずつ測り、処理ごとの時間の比をjob summaryに書きます。
遅くなっても失敗にはせず、表を出すだけです。

```bash
gh workflow run operation-benchmark.yml --repo kasahart/wandas --ref main \
  -f base=v0.18.0 -f candidate=main
```

### Pyodide checks / Pyodideの検証

Run the repository's Pyodide checks from its root:

```bash
bash scripts/test_pyodide.sh
```

The default command builds a candidate wheel and runs both prepublication
checks. CI runs them as separate required jobs:

```bash
bash scripts/test_pyodide.sh candidate-install  # Install the candidate wheel and run the browser-guide workload.
bash scripts/test_pyodide.sh candidate-system   # Run core and WAV tests against the candidate wheel.
```

The default command also runs a third check, which the nightly
`Full Compatibility` workflow runs too. It installs the optional extras that
work in Pyodide and checks the optional-feature rows of the
[support table](how-to/pyodide-browser.md#what-works-in-pyodide-pyodide).
Update that table in the same pull request when this check changes.

既定のコマンドは3つ目の検証も実行し、毎晩の`Full Compatibility`でも実行されます。
Pyodideで動く追加機能をインストールし、[対応表](how-to/pyodide-browser.md#what-works-in-pyodide-pyodide)の
追加機能の行を確認します。この検証を変えるときは、同じpull requestで表も更新してください。

```bash
bash scripts/test_pyodide.sh candidate-extras   # Check the optional-feature rows of the support table.
```

The [browser example](https://github.com/kasahart/wandas/blob/main/examples/pyodide/index.html)
pins a version already published to PyPI. The editor page next to it
(`examples/pyodide/editor.html`) pins the same version and is deployed with the
docs as the [live demo](https://kasahart.github.io/wandas/demo/). The install check is
independent of the candidate package version. Update both pins after publishing a
new version:

```bash
bash scripts/test_pyodide.sh browser-install
```

The release workflow also verifies the exact published version after uploading
to PyPI and before creating the GitHub Release:

```bash
bash scripts/test_pyodide.sh published VERSION
```

The [browser how-to](how-to/pyodide-browser.md) explains the user-facing API.
Check DOM behavior, CORS headers, and audio autoplay in a real browser for
your origin.

引数なしでは候補wheelを作成し、公開前の2種類の検証を実行します。CIでは
`candidate-install`（候補wheelのインストールとブラウザガイドの処理）と
`candidate-system`（候補wheelでの基本機能・WAV処理）を別々の必須ジョブにしています。
[ブラウザ例](https://github.com/kasahart/wandas/blob/main/examples/pyodide/index.html)は
PyPIで公開済みのバージョンを固定しています。同じ場所のエディタ版（`examples/pyodide/editor.html`）も同じバージョンを固定し、ドキュメントと一緒に
[ライブデモ](https://kasahart.github.io/wandas/demo/)として公開されます。候補のバージョンとは独立に
`browser-install`で確認します。新しいバージョンの公開後に両方の固定値を更新します。
リリースフローではPyPIへのアップロード後、GitHub Releaseの作成前に
`published VERSION`で公開物そのものを確認します。
利用者向けAPIは[ブラウザガイド](how-to/pyodide-browser.md)を参照してください。
DOM、CORSヘッダー、音声の自動再生は対象の配信元で実ブラウザでも確認してください。

## Code Quality Checks / コード品質チェック

Please perform the following checks before submitting a pull request.
プルリクエストを送る前に、以下のチェックを行ってください。

- Type check (ty):
  型チェック (ty):

  Preferred VS Code task:
  推奨 VS Code タスク:

  - `Run ty (red-knot) check`

  ```bash
  uv run ty check wandas tests scripts learning-path
  ```

- Format (ruff):
  フォーマット (ruff):

  Preferred VS Code task:
  推奨 VS Code タスク:

  - `Run ruff format`

  ```bash
  uv run ruff format wandas tests scripts learning-path
  ```

- Lint (ruff):
  リント (ruff):

  Preferred VS Code task:
  推奨 VS Code タスク:

  - `Run ruff check`

  ```bash
  uv run ruff check wandas tests scripts learning-path --config=pyproject.toml -v
  ```

- Lint with auto-fix (ruff, only when modifying the affected files):
  自動修正付きリント (ruff, 対象ファイルを変更する場合のみ):

  Preferred VS Code task:
  推奨 VS Code タスク:

  - `Run ruff check --fix`

  ```bash
  uv run ruff check --fix wandas tests scripts learning-path --config=pyproject.toml -v
  ```

## Building Documentation / ドキュメントのビルド

Documentation is built with MkDocs.
ドキュメントは MkDocs で構築されています。

- Build:
  ビルド:

  ```bash
  uv run mkdocs build --strict -f docs/mkdocs.yml
  ```

- Serve locally:
  ローカルサーバー起動:

  ```bash
  uv run mkdocs serve -f docs/mkdocs.yml
  ```

## Extending Frames and Operations / Frame・Operation の拡張

When adding a new Frame family, numerical Operation, public Frame method, or its
tests, follow the [Frame and Operation extension guide](contributing/frame-operation-extensions.md).
The guide includes the design decision, implementation boundaries, Recipe support,
test matrix, public documentation, and Agent reference route.
新しいFrame family、数値Operation、公開Frameメソッド、またはそのtestを追加する場合は、
[Frame・Operation拡張ガイド](contributing/frame-operation-extensions.md)に従ってください。
設計判断、実装境界、Recipe対応、test matrix、公開文書、Agentの参照経路をまとめています。

## Maintainer reference routes / 保守者向け参照先

- Maintainers changing repository agent instructions should use the
  [Repository Agent Harness guide](contributing/agent-harness.md).
  Repository Agent instructionを変更する保守者は、[Agent Harness guide](contributing/agent-harness.md)
  を参照してください。
- Maintainers changing `wandas/io/` should use the
  [I/O Contracts guide](contributing/io-contracts.md).
  `wandas/io/`を変更する保守者は、[I/O Contracts guide](contributing/io-contracts.md)
  を参照してください。
- Maintainers changing public API compatibility policy should use the
  [Public API stability policy](explanation/public-api-stability.md) and the
  [release-note template](release-notes/template.md) for classification and migration records.
  公開API互換性方針を変更する保守者は、[Public API stability policy](explanation/public-api-stability.md)
  と[release-note template](release-notes/template.md)を参照してください。

## Documentation Guidelines / ドキュメントガイドライン

### Bilingual Content / バイリンガル表記

Keep `README.md` and `README.ja.md`, the home page, the main tutorial, and
existing bilingual release notes synchronized when their shared contract changes.
Other technical pages may be English-only; do not duplicate API contracts there.
`README.md`と`README.ja.md`、home page、main tutorial、既存のバイリンガルrelease noteは、
共通契約を変更する場合に同期します。その他の技術ページは英語のみでもよく、API契約を
重複記載しません。

### Documentation Structure / ドキュメント構成

- `README.md` and `README.ja.md` own the product overview, minimum
  installation, optional-extra summary, one Quick Start, and primary links.
  `README.md` と `README.ja.md` は、製品概要、最小インストール、optional
  extra の概要、1つの Quick Start、主要リンクを正本として持ちます。
  The README extras list must name every `[project.optional-dependencies]`
  extra. README の extra 一覧には `[project.optional-dependencies]` の
  すべての extra を載せます。
  README images point at checked-in, valid image files in this repository.
  README の画像は、このリポジトリにコミットされた有効な画像ファイルを指します。
- `docs/src/index.md` is the documentation home and routes readers by goal;
  it is not another product overview or tutorial.
  `docs/src/index.md` は目的別に読者を案内する入口であり、製品概要や
  チュートリアルの複製ではありません。
- `docs/src/tutorial/` owns ordered learning for a first successful result.
  `docs/src/tutorial/` は最初の成功までの順序立った学習を扱います。
- `docs/src/how-to/` owns procedures for completing a specific task.
  `docs/src/how-to/` は特定のタスクを完了する手順を扱います。
  Their Python blocks run in `tests/docs/test_how_to_examples.py` on
  synthetic recordings; a block that cannot run there is listed in that test
  with a reason.
  how-to の Python ブロックは合成した録音で `tests/docs/test_how_to_examples.py`
  が実行します。実行できないブロックは理由とともにそのテストに列挙します。
- `docs/src/explanation/` owns cross-API concepts, reasons, guarantees, and
  constraints. `docs/src/explanation/` は API 横断の概念、理由、保証、制約を扱います。
  `scripts/calculation_verification.py` computes the tables of its Calculation
  Verification page while the site is built, and
  `tests/docs/test_calculation_verification.py` checks every row. The
  comparison with phonometry needs the `docs` group and Python 3.12 or later.
  Calculation Verification ページの表は、サイトの組み立て時に
  `scripts/calculation_verification.py` が計算し、
  `tests/docs/test_calculation_verification.py` がすべての行を確かめます。
  phonometry との比較には、`docs` グループと Python 3.12 以上が必要です。
- `docs/src/api/` contains only a short module overview and a mkdocstrings
  directive. API-specific contracts stay in Google-style Python docstrings.
  `docs/src/api/` は短い概要と mkdocstrings directive のみを持ちます。
- `docs/src/contributing/` owns current implementation, test, and extension
  procedures; `docs/design/` owns historical ADRs; release notes own version
  history. `docs/src/contributing/` は現行手順、`docs/design/` は ADR、release
  notes はバージョン履歴を正本として持ちます。
- `docs/src/contributing/frame-operation-extensions.md` - Frame and Operation extension workflow / Frame・Operation拡張手順

Do not add the same detailed explanation, table, code example, or API contract
to more than one page. Add a one- or two-sentence summary with a link to the
owner when another page needs a route. Keep the shared content of the README
pair, Home, and main Tutorial synchronized.
同じ詳細説明、表、コード例、API契約を複数ページへ追加しません。別ページから
案内する必要がある場合は、正本への1～2文の要約とリンクだけを残します。
README 日英版、Home、main Tutorial の共通内容は同期します。

### Review Checklist / レビューチェックリスト

When reviewing documentation PRs, verify:
ドキュメントのPRをレビューする際は、以下を確認してください：

- [ ] Maintained bilingual files are synchronized when their shared contract changes.
      維持対象のバイリンガル文書は、共通契約の変更時に同期されている。
- [ ] Code examples are valid and tested.
      コード例が有効でテスト済みである。
- [ ] Links are correct and not broken.
      リンクが正しく、切れていない。
- [ ] Formatting is consistent with existing documentation.
      既存のドキュメントとフォーマットが一致している。
- [ ] Public API docstrings use Google style, and the lightweight check
      `scripts/check_public_docstrings.py` passes: exports are documented, and
      `>>>` examples call only methods that exist.
      公開API docstringはGoogle styleを使用し、軽量なチェック
      `scripts/check_public_docstrings.py`が成功している（公開exportに説明があり、
      `>>>`の例が、ある関数だけを呼ぶ）。

# Repository Agent Guidance / リポジトリ Agent ガイダンス

Wandas keeps agent guidance intentionally small. Modern coding models should
infer ordinary engineering workflow from the task and repository rather than
follow a repository-specific planning or review pipeline.
Wandas の Agent guidance は意図的に小さく保ちます。通常の開発手順は repository 固有の
planning／review pipeline で規定せず、最新の coding model が task と repository から判断します。

## Ownership / 正本

- [`AGENTS.md`](https://github.com/kasahart/wandas/blob/main/AGENTS.md) contains only non-obvious invariants needed
  across repository work.
  [`AGENTS.md`](https://github.com/kasahart/wandas/blob/main/AGENTS.md)には、repository
  全体で必要な非自明のinvariantだけを置きます。
- Detailed developer documents own domain contracts.
  詳細なdeveloper documentがdomain contractを所有します。
- `.agents/skills` is reserved for specialized, repeatable work that benefits
  from exact commands or domain-specific checks.
  `.agents/skills`は、正確なcommandやdomain固有checkが有効な専門的・反復的作業に限定します。
  `.claude/skills` is a symbolic link to `.agents/skills` so that Claude Code,
  which discovers project skills only under `.claude/skills`, loads the same
  skills. Edit the skills under `.agents/skills`; on Windows, clone with
  `core.symlinks=true` to keep the link.
  `.claude/skills`は`.agents/skills`へのsymbolic linkです。Claude Codeはproject skillを
  `.claude/skills`からしか探さないため、同じskillを読ませます。編集は`.agents/skills`側で行い、
  Windowsでは`core.symlinks=true`でcloneしてlinkを保ちます。
- `CLAUDE.md` and `.github/copilot-instructions.md` only point to `AGENTS.md`.
  `CLAUDE.md`と`.github/copilot-instructions.md`は`AGENTS.md`だけを参照します。
- [`.claude/settings.json`](https://github.com/kasahart/wandas/blob/main/.claude/settings.json)
  turns rules that a command can check into Claude Code hooks, run by
  [`.claude/hooks/agent_checks.py`](https://github.com/kasahart/wandas/blob/main/.claude/hooks/agent_checks.py):
  ruff format after each Python edit; before a turn ends, ruff and ty on the
  Python files the agent edited in that session, sending the agent back once
  when they fail; and the CI environment install when a Claude Code on the web
  session starts. The hooks follow the edited files, so they cover linked
  worktrees and ignore other uncommitted work. It also allows the usual `uv run`
  check commands without a prompt. Tests stay in `AGENTS.md` because choosing
  the relevant tests needs judgment. Keep personal settings in the ignored
  `.claude/settings.local.json`. For Codex cloud, use the same `uv sync`
  command as the environment setup script.
  [`.claude/settings.json`](https://github.com/kasahart/wandas/blob/main/.claude/settings.json)は、
  commandで確かめられる規則をClaude Codeのhookにします。処理は
  [`.claude/hooks/agent_checks.py`](https://github.com/kasahart/wandas/blob/main/.claude/hooks/agent_checks.py)
  が行います（Python編集後のruff format、turn終了前にそのsessionで編集したPython fileへの
  ruff・ty（失敗したら一度だけ差し戻す）、Claude Code on the webのsession開始時のCI環境install）。
  hookは編集したfileを追うため、linked worktreeも対象になり、他の未commitの作業には反応しません。通常の`uv run`系checkは確認なしで
  実行できます。関係するtestの選択には判断が要るため、testは`AGENTS.md`に残します。個人設定は
  git管理外の`.claude/settings.local.json`に置きます。Codex cloudでは同じ`uv sync`を
  environment setup scriptに使います。
- [`.claude/review.md`](https://github.com/kasahart/wandas/blob/main/.claude/review.md)
  owns only the pull request review prompt used by
  `.github/workflows/claude-code-review.yml` and "@claude review"
  (`.github/workflows/claude.yml`): how to review, the checklist, severity and
  output. Its Recipe operation-version and release-note rules restate
  [Public API and Compatibility Policy](../explanation/public-api-stability.md)
  and the [release-note template](../release-notes/template.md); those
  documents win, so update `.claude/review.md` when they change.
  [`.claude/review.md`](https://github.com/kasahart/wandas/blob/main/.claude/review.md)は、
  `.github/workflows/claude-code-review.yml`と"@claude review"
  （`.github/workflows/claude.yml`）が使うpull request review promptだけを所有します
  （review手順、checklist、severity、出力）。Recipe操作versionとrelease noteの規則は
  [公開API・互換性方針](../explanation/public-api-stability.md)と
  [release-note template](../release-notes/template.md)の再掲です。それらが正本なので、
  変更したときは`.claude/review.md`も更新します。

Do not add generic planner, implementer, reviewer, publisher, workspace-hygiene,
or test-authoring agents. Do not add path-specific adapters when `AGENTS.md`, a
developer guide, or native repository discovery already provides the context.
Deterministic product contracts belong in product tests; agent prose should not
be frozen by a large policy test suite.

汎用 planner、implementer、reviewer、publisher、workspace hygiene、test authoring
agent は追加しません。`AGENTS.md`、developer guide、native discovery で十分な場合は
path-specific adapter も追加しません。決定論的な製品契約は製品 test で検査し、Agent 向け prose を
大規模な policy test suite で固定しません。

Before adding guidance, ask whether a capable model would predictably make a
Wandas-specific mistake without it. If not, prefer code, tests, API design, or
ordinary documentation.
guidanceを追加する前に、有能なmodelでもそれがなければWandas固有の誤りを予測可能な形で
起こすかを確認します。そうでなければ、code、test、API design、または通常のdocumentationを
優先します。

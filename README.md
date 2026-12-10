# rgit

Zero-dependency, pure-Rust Git implementation compatible on disk and over the wire with Git 2.39+.

Dual-licensed under `MIT OR Apache-2.0`.

## Workspace layout

The engine is split into deep, independently testable crates:

- `crates/rgit-hash-zlib` — SHA-1 (aarch64 hardware intrinsics + safe scalar fallback), CRC32,
  streaming RFC 1950/1951 zlib/deflate.
- `crates/rgit-object` — zero-copy object parsing and canonical serialization (`blob`, `tree`,
  `commit`, `tag`, identities/timestamps).
- `crates/rgit-odb-pack` — loose object store, packfile v2 reader/writer, delta chains, and
  whole-database operations (`repack`, `gc`, `fsck`, `prune`, ...). `Odb::unique_abbrev` is the
  only `core.abbrev`/unique-prefix policy in the workspace; `cli_util::abbrev_oid` and every
  rebase todo/autosquash/`merge -C` generator delegate to it.
- `crates/rgit-refs-config` — layered `gitconfig`, atomic lock protocol, loose/packed/symbolic
  refs, reflogs, ignore/attributes/pathspec matching.
- `crates/rgit-index-worktree` — `.git/index` codec, stat cache, racy-Git handling, worktree
  operations and linked worktrees.
- `crates/rgit-revwalk-diff` — revision walk, merge-base, diff engines, rename detection,
  blame/grep/apply/bisect.
- `crates/rgit-merge-rebase` — `ort` merge engine, sequencer (cherry-pick/revert/rebase), reset,
  branch/tag, stash. Rebase reuses the original commit object for an unchanged `pick`/`edit`
  that lands on its original parent (unless `--force-rebase`), matching Git's identity-preserving
  fast path (notably `rebase --keep-base`). Squash/fixup chains absorb each step's message before
  merging, so a conflict stop already carries the full draft; autosquash directive subjects
  (`fixup!`/`squash!`/`amend!`) are commented out in editor drafts and stripped from clean
  messages, matching Git 2.39.5 message composition. The same draft is committed as the interim
  `HEAD` and written to `MERGE_MSG`/`message` while a chain is still open; when the chain ends
  (including after `--skip` or a no-change `--continue`) it is cleaned before the final commit.
  A pre-step chain snapshot lets `--skip` (and a no-change `--continue`) drop the stopped commit
  without retaining its message segment.
  Interactive stops are classified for the CLI: `break`, `edit`, and `reword` are intentional
  successful pauses (exit 0), while conflicts, failed `exec`, and synthetic `--empty=ask`
  breaks stay non-zero. Generated `-r`/`--rebase-merges` todos use Git 2.39.5's branch-group
  layout (`label onto`, a blank line plus `reset` before each group, `label`s from
  `Merge branch/tag '...'`, and abbreviated `merge -C` ids) so `FAKE_LINES` indexing matches
  Git. Persisted built-in `-s`/`-X` options are translated into `MergeOptions` on every
  `pick`/`squash`/`fixup`/`merge` replay via one helper, so `--continue`/`--skip` keep the
  initial strategy semantics.
  Cherry-pick/revert expose `SequencerCallbacks`/`*_with_callbacks`: `-e` edits each created
  commit's real draft (after `-x`/`-s` formatting), persists `options.edit`, and on a
  multi-commit `--continue` edits the conflict-resolved pending commit plus every remaining
  commit; single-commit sessions never persist options and therefore never edit on `--continue`.
- `crates/rgit-transport` — pkt-line/sideband framing, protocol v1/v2 servers, local/HTTP/SSH
  transports, and the pure `filter` module that parses and canonicalizes partial-clone
  `--filter` specs (`blob:none`, 1024-based `blob:limit=<n>[kmg]`, `tree:<depth>`,
  `object:type=<t>`) and exposes depth-aware object-omission predicates. Unknown and `combine:`
  specs pass through verbatim without filtering, and the module never performs I/O or spawns a
  process. The `promisor` module discovers the partial clone's source remote
  (`extensions.partialClone`, then the first `remote.<name>.promisor=true`), exposes Git's two
  distinct `GIT_NO_LAZY_FETCH` policies (client default *allowed*, server/`upload-pack` default
  *disabled* unless explicitly `0`), gathers missing blobs reachable from commit/tree roots via
  the shared filter predicates, and either runs `remote.<name>.uploadpack` through the single
  `ssh.rs` subprocess boundary or fetches exact OIDs in-process and verifies them with the
  caller's `Odb` handle. Server-side collection retries after `Error::MissingObject`; when the
  policy forbids it, `upload-pack` prints
  `lazy fetching disabled; some objects may not be available`.
- `crates/rgit-cli` — dispatcher, global options, and command wiring. Shared `cli_util`
  prefetch helpers (`prefetch_tree_blobs`, `prefetch_commit_tree_blobs`) consult the
  transport promisor discovery once, walk only a tip's immediate tree (never commit parents
  or upstream ranges), and lazy-fetch exactly the missing blobs; repositories without a
  promisor remote return before any object read or network work. Every narrow prefetch point
  uses those helpers (or the transport promisor helpers for the `pack-objects` retry):
  1. target-tree checkout/clone via `checkout_tree_case_aware` (`cmd/checkout.rs`,
     `cmd/clone.rs`, `cmd/merge.rs`, `cmd/rebase.rs`);
  2. rebase's deduplicated explicit `final_upstream_oid`, `final_onto_oid`, and
     `final_range_base_oid` tips before sequencer replay, so `--reapply-cherry-picks` fetches
     the merge-base tree while blobs reachable only through skipped upstream commits stay
     missing;
  3. push's deduplicated planned new tips before the receive fsck preflight / transmission,
     so a partial clone's push pack contains the omitted blobs in one batch;
  4. the `pack-objects` positive reachability walk, which retries a missing object through
     `rgit_transport::lazy_fetch_objects` before reporting it missing.
  The `GIT_TRACE_PACKET` text `fetch> filter <normalized>` always comes from
  `rgit_transport::filter`, never a second CLI parser or raw caller string: `blob:limit=1k`
  traces as `blob:limit=1024`. Local/`file://` clone and fetch trace the in-process exchange
  without a wire tracer, while push emits exactly one synthetic `fetch> done` for its one
  real batch prefetch; `cmd_send_pack` never emits either line. Local/file `LocalQuickfetch`
  applies the requested `--filter` when repairing missing objects, so it cannot silently copy
  blobs that a filtered fetch deliberately omitted.

## Extension programs

Git invokes repository-owner-configured programs at a handful of extension points: editors,
hooks, `!alias` shell commands, `GIT_EXTERNAL_DIFF`, custom merge drivers/strategies,
`filter.<driver>.clean`/`.smudge`, and `trailer.<token>.command`/`.cmd`. These are the only
child processes rgit ever starts, and they all flow through the single subprocess boundary in
`crates/rgit-transport/src/ssh.rs`:

- `run_program` — direct execution; rejects a local program named `git`.
- `run_shell` — Git `prepare_shell_cmd()` semantics: `<command> "$@"`, so extra arguments are
  always distinct argv entries.
- `run_shell_capture` — same shell boundary with stdout captured, used by `GIT_EXTERNAL_DIFF`
  so `--output=<file>` still receives the program's output.
- a configured promisor `remote.<name>.uploadpack` runs directly through `run_program` (or
  through `run_shell` when the configured value needs shell parsing) with inherited stderr;
  a non-zero exit is surfaced and no local `git` is spawned.
- `ProgramEnv` / `ProgramIo` — variable set/remove overrides and inherit/null stdio.
- `!alias` bodies that are not a pure `git ...` invocation execute through `run_shell` from the
  repository top (or the invocation directory outside a repository). Only `GIT_PREFIX` is added;
  `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE` are inherited from the caller, never synthesized.
- `GIT_EXTERNAL_DIFF` / `diff.external` run once per changed path with Git's seven-argument
  contract (`path old-file old-hex old-mode new-file new-hex new-mode`), including worktree,
  index/`--cached`, and `--no-index` diffs.
- `rebase --exec` runs its shell line through `cmd::exec::run_shell_line` from the worktree top
  with the ambient environment (no injected `GIT_DIR`/`GIT_WORK_TREE`), so pipelines,
  redirections, and variable expansion behave exactly as in Git.
- `cmd::exec::find_program_on_path` is pure PATH probing for `git-merge-<name>` strategies: it
  never spawns the candidate and never returns a program whose basename is `git`, so the
  spawn-time "no local git" invariant cannot be bypassed by lookup.
- Custom merge strategies are dispatched by name: the built-in set is owned by
  `rgit_merge_rebase::is_builtin_merge_strategy`, and every other `-s <name>` resolves to an
  external `git-merge-<name>` program. `cmd::merge_strategy::is_builtin_strategy` delegates to
  that single predicate, so there is no second built-in literal list.
- `cmd::merge_strategy` is the single deep module for external strategies: it resolves
  `git-merge-<name>` from `PATH` (anchoring relative entries like `.`), passes
  `[--<option>]... <merge-base>... -- HEAD <remote>...` with `GIT_PREFIX` and
  `GITHEAD_<oid>=<refname>`, runs from the worktree top, adopts the helper-owned index tree,
  and returns the helper's exact exit code. `cmd::merge`, the CLI merge-rebase loop, and the
  library interactive/`-r` rebase all use this one spawn rule instead of duplicating
  argv/env/index handling; none of them re-runs an in-process merge or overwrites the helper
  result after a successful exit.
- `rebase -s <external>` (including `-i`/`-r`) persists the strategy and its `-X` options for
  `--continue`/`--skip`: the CLI merge-rebase loop writes
  `.git/rebase-merge/rgit-cli-strategy` and `.git/rebase-merge/rgit-cli-strategy-opts`, while
  the library path records `strategy=` / `strategy_option=` in
  `.git/rebase-merge/rgit-opts`. Each pick passes its original parent before `--` plus `HEAD`
  and the pick OID, commits the helper-owned staged tree directly, and on a conflict leaves
  the helper-owned worktree/index untouched while writing only rebase stop metadata for
  `--continue`.
- `cmd::exec::run_trailer_command` binds `trailer.<token>.cmd` values as real argv (`$1`) and
  replaces only the first literal `$ARG` for the deprecated `.command` form; it returns `None`
  on a non-zero exit/spawn failure but keeps a successful empty output as `Some("")`, which is
  what the trailer applicator needs for Git-compatible `ifexists` handling.
- `cmd::trailer::apply_trailers_with_runner` is the single command-aware trailer applicator
  (`cmd::commit` passes `cmd::exec::run_trailer_command`): `.cmd` takes precedence over
  `.command`, each `.command` rule contributes one auto-added empty-valued argument before
  explicit `--trailer` entries, a command failure becomes an empty value rather than an error,
  and `trailer.<token>.{key,where,ifexists,ifmissing}` still govern placement. The pure
  `apply_trailers_bytes` wrapper remains command-free for merge/cherry-pick/signoff callers.
- `cmd::exec::run_filter_command` runs a clean/smudge command with binary input on stdin and
  reads binary output back, using a unique private temp directory (removed on every path)
  because the process facade deliberately exposes no pipe primitive.
- `cli_util::apply_clean_filter_repo` / `apply_smudge_filter_repo` are the repository-aware
  filter entry points: they first try the in-process `eval_filter_command` fast path
  (`cat`/`sed`/`tr`) and only fall back to `cmd::exec::run_filter_command` for arbitrary
  commands. The `config_has_clean_filter` / `config_has_smudge_filter` guards keep repos with
  no filter drivers at zero extra worktree reads and zero spawns, which is what preserves the
  clean-`status` zero-I/O invariants. `add`/`commit`, checkout safety comparisons, and the
  reset/rebase apply-to-worktree path all use these helpers.
- `checkout-index` resolves both `eol` conversion and `filter=<driver>` from the worktree
  `.gitattributes` at the root and along the entry's ancestor directories (the untracked
  `path1/.gitattributes` case in `t2003.9`). Smudge runs before CRLF translation, and both
  conversions share one ancestor-walk helper instead of separate attribute loaders.

`crates/rgit-cli/src/cmd/exec.rs` is the deep CLI facade on top of that boundary (editor
resolution, hook lookup/execution, `GIT_PREFIX` propagation, `ENOEXEC` shell fallback). Git
semantics themselves always run in-process; no `git` binary is ever spawned.

### Editor policy

`cmd::exec` is the single owner of Git's editor policy; commit, tag, branch description,
`rebase -i`, the sequencer (cherry-pick/revert `SequencerCallbacks::message_editor`), and
`git var GIT_EDITOR`/`GIT_SEQUENCE_EDITOR` all delegate to it (no duplicate resolvers):

- Normal editor precedence: `GIT_EDITOR` > `core.editor` > `VISUAL` (only on a non-dumb
  terminal) > `EDITOR` > `vi`.
- Sequence editor precedence: `GIT_SEQUENCE_EDITOR` > `sequence.editor` > normal editor.
- `terminal_is_dumb()` mirrors Git: an unset `TERM` is dumb, as is `TERM=dumb`. Without an
  editor Git fails with exactly `Terminal is dumb, but EDITOR unset`.
- Set-but-empty values are preserved (they suppress lower-precedence sources); only unset
  variables/config keys fall through.
- `edit_text`/`edit_content_file` run editors from the worktree top and export `GIT_PREFIX`,
  so rebase/sequencer editors behave like Git even when rgit was invoked in a subdirectory.

## Closure verification

The upstream suite manifest is `tests/passing_manifest.txt`: one sorted, unique
`git-2.39.5` `t/` ID per line. It currently locks all **436** modern-core scripts
(8,805 active assertions), and no suite is unlocked between closure runs.

```
HARNESS=/Users/tomiya/Code/loongtree/benchmarks/rust-git/eval-harness.mjs
RUSTFLAGS="-D warnings" cargo test --workspace
node "$HARNESS" --gate
node "$HARNESS" --all
node "$HARNESS" --perf
```

`--gate` replays every locked script (436/436) and `--all` additionally runs the
6-layer I/O/performance audit, Smart HTTP and SSH interop, and the Loongtree
self-hosting gate. Structural invariants checked at closure time:

- Every crate dependency is an internal `{ path = "..." }`; there is no `build.rs`.
- `Command::new` appears only in `crates/rgit-transport/src/ssh.rs`. `run_program` and
  the SSH invocation validator reject a local program whose basename is `git`; the SSH
  command resolves only `GIT_SSH_COMMAND`, `GIT_SSH`, or `/usr/bin/ssh`.
- Every crate root except `rgit-hash-zlib` declares `#![forbid(unsafe_code)]`; the hash
  crate alone uses `std::arch::aarch64` intrinsics with a safe scalar fallback.
- `Odb::unique_abbrev` is the only unique-prefix growth loop; `cli_util::abbrev_oid` and
  rebase todo/autosquash/`merge -C` generation delegate to it.
- `cmd::exec` is the sole editor/hook/process facade; `cmd::merge_driver` and
  `cmd::merge_strategy` are the only external merge driver/strategy dispatchers.

# Provenance

This file records where the code in this repository (github.com/jlimaz/argus) comes from and who wrote it. Each statement below can be checked with the commands in [Reproducing these results](#reproducing-these-results).

## Hackathon origin

- Argus was built at SprintHack@ND by Gabriel da Silva Marques and José Lima. The Innovation Sprint Lab program page (https://innovationsprintlab.com/#program) lists SprintHack@ND as "Saturday October 3 to Sunday October 4" (2026).
- The first commit in this repository is `0d798592cfe0cb60691b8a13ccac7b762c4f0539` ("feat: first version", 2026-10-03T20:02:16-04:00, jlimaz).
- The state at the end of the hackathon is the annotated tag `hackathon-final`, on commit:

  | Field | Value |
  |---|---|
  | Commit | `0a4fd344a3f9dc50c8f90b1501c34bd1854e0f67` |
  | Date | 2026-10-04T16:24:44-04:00 |
  | Author | Gabriel da Silva Marques |
  | Message | Revise README for Argus project details |

  This is the last commit on `main` dated October 4, 2026.
- Two commits on `main` are dated after the tag. Both are by Gabriel da Silva Marques, and both come before any work in the fork:
  - `e7b8e6deeabe2a8db3702b3ec322c610ebb87bb0`, 2026-10-05T10:43:01-04:00, "docs: add project presentation". It adds `documentation/index.html` only.
  - `6cde2e060c424dbe058e3d78f47c0c8029093688`, 2026-10-05T10:54:17-04:00, "Merge pull request #4 from jlimaz/docs/readme-argus".
- Commit `e64af6e3ef93a6f9d4de3cc2c6d4124c4efc229a` (2026-10-04) shows that the repository was earlier at github.com/jlimaz/undefined-sprint-hack.
- No LICENSE file existed in any commit before this one.

## Authorship

`git shortlog -sne hackathon-final`:

```
    14	Gabriel da Silva Marques <153626932+Gabriel-smm@users.noreply.github.com>
    11	jlimaz <jose.lima@sou.inteli.edu.br>
     3	José Lima <jose.lima@sou.inteli.edu.br>
```

`git shortlog -sne main`, with `main` at `6cde2e060c424dbe058e3d78f47c0c8029093688`, before this change:

```
    17	Gabriel da Silva Marques <153626932+Gabriel-smm@users.noreply.github.com>
    11	jlimaz <jose.lima@sou.inteli.edu.br>
     3	José Lima <jose.lima@sou.inteli.edu.br>
```

`jlimaz` and `José Lima` are the same person (José Lima). Both names use the same email address.

`git shortlog -sne --all` also lists other authors. Their commits are reachable only from branch `feat/lean-demo-ui` (open pull request #7) and tag `design-backup-2026-12-02`, which both point to commit `b032beeeca6f5103ff4b9dc34433264530b46ea4`. They hold fork-era work, and the LICENSE does not cover them.

## The fork and incoming code

The fork https://github.com/Gabriel-smm/argus contains later work by several contributors. **The fork is not covered by this LICENSE.**

Only code written by Gabriel da Silva Marques or José Lima may come into this repository. Each such file must be listed below with its source commit hash.

| File | Source repository | Source commit | Author |
|---|---|---|---|
| _(none yet)_ | | | |

## Reproducing these results

Run these from a clone of this repository after `git fetch --all --tags`:

```sh
# LICENSE history: the only commit listed is the one that added it
git log --all --oneline -- 'LICENSE*'

# The hackathon tag and its commit
git show --no-patch hackathon-final

# Commits on main dated after the hackathon, up to 6cde2e0
git log 6cde2e060c424dbe058e3d78f47c0c8029093688 --since=2026-10-05T00:00:00-04:00 --format='%H | %ad | %an | %s' --date=iso-strict

# Authorship
git shortlog -sne hackathon-final
git shortlog -sne 6cde2e060c424dbe058e3d78f47c0c8029093688
git shortlog -sne --all

# Refs that carry fork-era commits
git ls-remote origin
git rev-parse origin/feat/lean-demo-ui 'design-backup-2026-12-02^{commit}'

# Earlier repository name
git log -1 --format='%H %s' e64af6e3ef93a6f9d4de3cc2c6d4124c4efc229a
```

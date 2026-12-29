# Public H100 reference branch search

Checked on 2026-12-29 UTC. This is source discovery only; no GPU experiment was
started and no historical runtime or optimization baseline was changed.

The requested `experiments/reproducible-benchmark` branch is not currently exposed
by the official repository. A cache-bypassed GitHub matching-refs request returns
only `refs/heads/master`, commit `97a1c8b14f26f387214c8cfb8fc7e890390b93b4`.
The official repository has no public tags at this observation. Its two public
forks and both open/closed PR records were also inspected.

| Candidate | Fixed commit | Source finding |
|---|---|---|
| [orange-ape/anemoi, server-snapshot](https://github.com/orange-ape/anemoi/tree/65fd861032cc1c7856a10191278e23985f325171) | `65fd861032cc1c7856a10191278e23985f325171` | Closest reproduction-oriented name. Root commit is “Initial snapshot of MiniMax-H3 reproduction”, with no parents. The native executor, backend wrappers and mainloops inspected have identical Git blob IDs to official master. No new native SM90 dispatch was found. |
| [DDsacu/anemoi, feat/sm89-q128-k64-d64](https://github.com/DDsacu/anemoi/tree/57ace0bec9dbbe8954575166343117081bbb33d3) | `57ace0bec9dbbe8954575166343117081bbb33d3` | SM89 Q128/K64 D64 support; also the head of official PR2. Not an H100 branch. |
| [Official historical PR1, feat/evg-release](https://github.com/anemoi-project/anemoi/pull/1) | `ee27086262fda39558c72df5f9a16c856c1e9623` | Older MiniMax-H3 setup/MPA release work. The inspected native source tree is under SM89, not a demonstrated SM90 implementation. |

The `server-snapshot` tree is an orphan snapshot, so GitHub's normal ancestor
comparison returned404. Instead,92 Attention/build/benchmark-related file blob
IDs were compared with the fixed official baseline. Only two inspected files
differ:

- `setup.py`: force-include `assert.h` instead of `cassert`.
- `csrc/attention/cuda/sm120/q64_attention_host.cu`: replace a braced temporary
  pair list with a named array before its validation loop.

These are build/host-C++ compatibility changes, not a Hopper attention pipeline.
The unchanged official MiniMax-H3 dispatch explicitly handles SM89 and SM120;
its other-device branch raises an error. This does not establish that every
possible model/backend in that snapshot cannot run on H100; it does rule out
treating this snapshot as the requested native-SM90 MPA implementation.

The snapshot's downloaded files were checked against GitHub Git blob SHA1 and
also recorded with SHA256. Small API inventories, fixed source files and hashes
are retained outside this checkout under:

`optimization/evidence/source_refs/`

Conclusion: no currently public branch inspected can be identified as the named
H100 reproducible-benchmark version. Do not replace the optimization baseline or
claim an H100 kernel audit from these lookalikes. A deleted/private/detached fork
outside the exposed network remains possible and is not ruled out by this search.

# roadmap

open problems from `MANUAL.md` §14. numbering matches
the manual's own list; item 3 (virtio no-entitlement ANE access) is
intentionally excluded — see the scope note in `README.md`.

| # | item | manual ref |
|---|---|---|
| 1 | disassemble the h17 ANE firmware (`hyperion_j71y`) | §5.5, §14.1 |
| 2 | decode the 0x948-byte `ProgramSendRequest` struct | §5.3, §14.2 |
| 4 | research espresso, the placement engine beneath CoreML | §9.5, §14.4 |
| 5 | build a GPU profiler on `AGXGPURawCounterBundle` | §4, §14.5 |
| 6 | write sme/sme2 kernels | §2, §12, §14.6 |
| 7 | complete the bandwidth measurement sweep | §3, §14.7 |
| 8 | trace the ANE cache-lease lifecycle | §14.8 |


## conventions

- new findings carry the manual's confidence-tag discipline:
  [verified]/[measured]/[estimate]/[belief], same as the manual.
- an item counts as closed when the finding makes it back into
  `MANUAL.md`, not just when work happened.

# M-series-mac-research

research notes on Apple M5-series internals (ANE, GPU, CPU, memory,
power) plus a program of measured optimization work on the same hardware.

**test machine:** a MacBook Pro with the M5 Pro chip (Mac17,9) running
macOS Tahoe 26.5. everything here was probed and measured on that one
machine — other M5-series parts and other macOS versions may differ.

## contents

- [`MANUAL.md`](MANUAL.md) — the full research/optimization manual, as written.
- [`ROADMAP.md`](ROADMAP.md) — open problems.

## confidence tags

carried over from the manual because they're load-bearing for how anything
here should be read:

- **[verified]** — checked live (registry, disassembly, signatures, byte-level file inspection)
- **[measured]** — benchmarked on this machine, not independently re-run by anyone else
- **[estimate]** — plausible, never actually measured
- **[belief]** — folklore or string-level inference

none of these have been independently verified by a second party or a
second machine. until that happens, treat the whole document as one
person's findings on one machine, not an established reference.

## scope note

one item from the manual's open-problems list is deliberately **not**
tracked as work here: the "no-entitlement" ANE access path via virtio
paravirtualization (§5.6 / §9.5 / §14 item 3). everything else in the
open-problems list is hardware characterization — disassembly, protocol
decoding, a counter-based profiler, ISA feature use. that one item is
different in kind: it's a way to route around an access control Apple put
there on purpose (the manual's own words: "the exclave boundary exists so
a compromised kernel cannot forge ANE work"). it stays documented in
`MANUAL.md` for completeness. it's not on `ROADMAP.md`.

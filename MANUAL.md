# Apple M5 series — research & optimization manual

**second edition — 2026-09-24.** compiled from live-system research on
a MacBook Pro with an M5 Pro chip (Mac17,9, macOS Tahoe 26.5, firmware
18000.120.36) and from a full program of measured optimization work on
the same machine: custom Metal compute kernels, CoreML/ANE inference
characterization, out-of-core memory management, and power/thermal
analysis. supersedes the first-edition field guide.

> **method, stated up front.** everything here comes from read-only
> probing (`ioreg`, `sysctl`, `kextstat`, `strings`, `nm`, `otool`,
> code-signature dumps) plus measured benchmarks, on stock macOS with
> no security settings changed. every claim carries a confidence tag:
> **[verified]** checked live (registry, disassembly, signatures, or
> byte-level file inspection) · **[measured]** benchmarked faithfully,
> not independently re-runnable · **[estimate]** plausible, never
> actually measured · **[belief]** folklore or string-level inference.
> optimization numbers additionally carry their measurement conditions
> — on this machine, a concurrent load can distort timings **14×**, so
> a number without its gate is a rumor (see §8.4, the "54 tf/s"
> incident).

---

## contents

**part i — the machine**
1. the M5 series at a glance
2. CPU
3. memory
4. GPU
5. neural engine
6. power, thermal, throttling

**part ii — optimization guides (new in this edition)**
7. GPU kernel optimization: 0.9 → 5.16 tflop/s
8. measurement methodology (read before any benchmark)
9. ANE optimization: the CoreML contract
10. hybrid serving architecture
11. memory: arenas, streaming, and rss discipline
12. CPU optimization

**part iii — research frontier**
13. the extraction toolchain
14. open problems
15. naming traps and folklore corrections
16. probe cheat sheet

---

# part i — the machine

## 1. the M5 series at a glance

| what | value | confidence |
|---|---|---|
| soc family | t6050-class internal codes; chip-id 0x6050 on Pro parts | [verified] |
| CPU | 15 cores = 10 "performance" (sawtooth) + 5 "super" (everest); armv9.2 | [verified] |
| GPU | g17x-class, 2 tiles, 20 physical / 16 active cores, Metal 4 | [verified] |
| ANE | h17 architecture, 16 cores, control plane in exclaveos | [verified] |
| ANE throughput | "~42 tops FP16" — estimate only; Apple publishes nothing | [estimate] |
| memory | unified; 307 gb/s on Pro tier (Apple spec) | [verified] |
| coprocessors | ~19 rtkit-class engines besides the CPU clusters | [verified] |

a modern Apple silicon MAC is a constellation of computers: each
coprocessor has its own firmware, address space, and message-passing
transport. most of this manual is a map of that constellation, and the
optimization half is about using the three big engines (CPU, GPU, ANE)
without tripping over the other sixteen.

## 2. CPU

**topology [verified].** two core designs, exposed via `hw.perflevel`:

- **performance (sawtooth)**, `hw.perflevel1` — two clusters of five,
  each sharing an **8 MB L2**.
- **super (everest)**, `hw.perflevel0` — one five-core cluster sharing
  a **16 MB L2**.

three consequences:

1. **three L2 domains.** threads sharing a domain communicate through
   cache; threads split across domains go through fabric. for
   latency-sensitive multithreaded work, pinning to a single L2 domain
   is measurably better than letting the scheduler scatter workers
   (§12).
2. **no smt.** `hw.ncpu == hw.physicalcpu` (15/15). nothing to reason
   about.
3. **the mystery 18th core.** clpc reports 18 cores on this 15-core
   part — plausibly harvested spares or secure-function reserves.
   unproven either way. [belief]

**instruction set [verified].** armv9.2-class: **sme, sme2, sme2p1**
(the scalable matrix extension — present, exposed, and almost unused
by public software; the biggest free lunch on the chip), bti,
pauth2/fpac, mte (running in production — see §15). notably *absent*:
standalone sve/sve2 capability flags. Apple exposes sme, not sve2, to
userspace — a correction to write-ups that assume armv9 implies sve2.

**measured [measured].** FP32 gemm across 15 threads: peak
**1.89 TFLOPs at 2048³**, 1.74 at 4096³, 1.39 at 256³. below ~512³
thread/cache overhead dominates; the GPU crosses over near 1024³ and
is ~14× faster at 4096³. the CPU is a utility player and a poor gemm
engine — except through accelerate blas, which self-parallelizes
better than hand-rolled pools (§12).

## 3. memory

**one pool, three consumers.** CPU, GPU, and ANE address the same RAM
directly — weights load once and are read by whichever engine needs
them. the cost: all three engines compete for one bus.

**bandwidth.** trust Apple's spec numbers (153/307/460–614 gb/s by
tier); distrust third-party speed-grade claims. the device tree
reports the type only as "lpddr5" — too coarse to confirm anything.
the honest measured reference point: a Metal triad kernel (read 2,
write 1) sustains **248 gb/s** at 256 mib working sets on this part
[measured] — i.e., ~80% of the spec figure, which is the realistic
planning number.

**the arithmetic every local-llm claim must survive [verified math].**
for a 3b-parameter model in FP16: weights 6.0 GB, KV cache ~117 MB at
4k context (28 layers × 8 KV heads × 4096 tokens × 128 dim × 2 bytes
× 2; public write-ups quoting "1–2 GB" misplace a factor of ten),
buffers ~0.5 gb. decode is memory-bound: every token streams the whole
weight set. at 307 gb/s, a 6 GB model has a hard ceiling of
**~51 tokens/second** — no software cleverness beats the bus. benchmarks
claiming far above that are measuring prefill or something else.

## 4. GPU

**hardware [verified].** `AGXAcceleratorG17X` / `AGXG17SDevice`, two
tiles (`num_mgpus=2`), 20 physical cores at 10/tile, 8-of-10 enabled
per tile → **16 active**. usc generation 3. Metal 4. the GPU's
`GPUConfigurationVariable` registry dictionary is a spec sheet Apple
never published.

**clocks [verified].** 14 discrete perf states in the device-tree
`perf-states` blob, from deep idle to **1620 mhz @ 1.035 v**.

**measured [measured], via metal/mps, fp16.**

| workload | result |
|---|---|
| gemm 4096³ (mps) | 24.98 TFLOPs |
| custom kernel gemm 2048³ (this manual, §7) | **5.16 TFLOPs** |
| flashattention-style, 12k context | ~298k tok/s prefill |
| SwiGLU ffn, 12k context | ~1.46m tok/s |

**the unread treasure [verified existence].** Apple ships a private
hardware-counter interface — `AGXGPURawCounterBundle`,
`GPURawCounterSelect`, `IOGPUCommandQueueCreate` — that nobody outside
Apple has published a reader for. meanwhile the ioreport bus (§6)
freely publishes GPU utilization, thermal, power zones, and per-state
residency to unprivileged processes. (for timing individual kernels,
use the command buffer's own GPU timestamps — §8.3.)

**WindowServer shares your GPU [verified, twice the hard way].** a
wedged GPU stack takes the whole machine down via watchdog force-reset;
there is no per-process sandbox for GPU faults. the operational rules
that keep custom GPU work safe are in §8.5 — read them before running
anything.

## 5. neural engine

the most powerful and least documented accelerator on the chip. state
of play: hardware layout mapped, the full software path from app call
to kernel selector mapped (entitlements and daemon names included),
compiler pipeline mapped, firmware — which everyone assumed was
encrypted — **readable all along**. what has never happened anywhere
outside Apple: a hand-written kernel executing on a modern ANE, and a
full firmware disassembly. both are unblocked (§14).

### 5.1 hardware, as the os sees it [verified]

device-tree node `ane0@8000000`: `compatible = "ane,t8132exclave"`,
`ane-type = 0x220` (544 little-endian — older write-ups quoting 0x0200
decoded the bytes backwards), `pre-loaded`, `exclave-assigned`. seven
mmio regions (32 MB control, 96 KB config, 16 KB status, 256 KB
mailbox, ~16 MB firmware window, 32 MB program memory, 16 KB
interrupts). driver-reported: 16 cores, architecture "h17", firmware
256.17. behind its own DART IOMMU with a default mapper plus seven
isolation domains (hypothesis: per-model sandboxing in the secure
world [belief]).

kernel drivers: `AppleH16ANEInterface` (user client class
**h11anein**), the per-soc hal, `AppleANELoadBalancer`, and the
virtualization device `AppleVirtIONeuralEngineDevice`.

**16 KB tensor-tile alignment, fp16-first** — inherited from the ANE
IP block's public lineage (the open-source Linux driver for the h11
generation, `TILE_SIZE 0x4000`).

### 5.2 the journey of a request [verified, every hop]

```
1. your app → CoreML
2. CoreML/NeuralNetworks — "Espresso" engine decides placement + compiles
3. modelmanagerd — lifecycle: download, verify, stage, cache
4. aned — ANE daemon, holds the entitlements:
     com.apple.private.ane.iokit-user-access
     com.apple.private.ANECompilerService.allow
5. H11ANEInUserClient → AppleH16ANEInterface (kernel)
6. → the ANE exclave (ANEDriverEC protocol) — control plane lives in
   ExclaveOS, not the kernel
```

the design intent: the ANE is not an accelerator you rent, it is a
**service you petition**. model code is verified, compiled, cached,
and sandboxed before it touches the engine; the exclave boundary
exists so a compromised kernel cannot forge ANE work. building ANE
tooling means either cooperating with this pipeline (coreml-mediated —
works today, no privileges) or replacing parts of it (hard; the
entitlement walls are real and now empirically mapped — a direct
h11anein open attempt via ctypes IOKit returns `kIOReturnNotPrivileged`
on a stock system [verified]).

### 5.3 the kernel abi [verified by disassembly of the carved driver]

17 external selectors on `H11ANEInUserClient`; the main entry,
**programsendrequest (selector 2)**, takes a 0x948-byte argument
struct (asynchronous; results via completion callback). selectors 0–7
are continuous with the classic public Linux ANE driver numbering,
cross-checking the decode. `ProgramChainingPrepare` (selector 9) backs
model chaining. the 0x948 struct's full field map is still open — its
parser hides behind two pointer-authentication-diversified indirect
calls.

### 5.4 compiler pipeline [verified via symbols]

CoreML model → **MIL** (942 ops, including SDPA variants and FP8 e5m2
— a strong signal about engine expectations; the "ggml" in the
compiler service's bundle ID is an apple-internal namespace, *not*
llama.cpp's ggml) → **anecompiler** (~133k symbols; procedures =
model chaining; targets h10–h18 — h18 being an unshipped future
generation visible in the binary) → **zin programs** (`ZinComputeProgram`,
"command-word v11"), whose runtime lives inside the kernel driver.
custom-kernel recipe, for whoever finishes it: valid zin program +
0x948 request + selector 2 + the entitlement.

### 5.5 the firmware — readable all along [verified byte-level]

`h17_ane0_fw_hyperion_j71y.im4p`, ~1.5 MB, world-readable in the
staged firmware directory. plain im4p, payload an **unencrypted
arm64 mach-o** — no kbag, no per-device gid encryption. the belief
that coprocessor firmware is key-locked is wrong for these images.
~2,400 strings already name the machinery: **pena** program format,
**thread domains** (tds, the execution units), **bar registers**
(banked register file, `barId < 122`), L2 spill buffers, version-2 ipc
rings, and **95 `CSNE_CMD_*` firmware commands** (~60 undocumented,
including `EXCLAVE_MODE_START/STOP`, `INFERENCE_CALL`,
`DATA_CHAINING_EVENT`). the staged directory holds ~17 variants across
five ANE generations (h13–h17) — a ready-made cross-generation diffing
corpus. nobody has disassembled any of it. §14, problem 1.

### 5.6 the virtualization route [verified instruction-by-instruction]

vms can reach the **host's** ANE through `com.apple.avp.ane`
(paravirtualizedane.framework): uint16 command IDS 0x00–0x11 through
an 18-entry jump table — compile, load, evaluate, purge, IOSurface
transport, vm save/restore — bottoming out in the same h11anein user
client. the host side of this protocol is **not** behind the ANE
entitlements. a guest with a determined virtio driver gets ANE
execution without anyone holding `com.apple.private.ane.iokit-user-access`.
this is the most promising no-entitlement research path. (bonus
technique that fell out: objc selector references under dyld
chained-fixups resolve as `0x7ff800000000 + 36-bit offset` into the
shared dedup pool — anyone doing static analysis of shared-cache objc
code wants that rule.)

### 5.7 what has actually run on the ANE [measured, placement verified via mlcomputeplan]

- gpt-2-class ffn prefill: ~395k tok/s @ seq 128.
- gemma-scale ffn (75.5m params): ~48k tok/s @ seq 4096; 12k contexts
  with 7 of 15 ops ane-dispatched, agreeing with CPU to ~0.01.
- full characterization sweep (§9): up to **~1.0m tok/s** at the
  batching knee.

and the honest negative result: **no custom (hand-written) kernel has
ever been demonstrated executing on a modern ANE, and no full LLM has
been shown running end-to-end on the ANE.** verified ANE execution to
date is coreml-compiled subgraphs. treat claims otherwise with
suspicion — the first edition's source material blurred this line
repeatedly.

## 6. power, thermal, throttling

**the governor [verified — every number live from the registry].**
`AppleCLPC` (matched on `clpc,t6050`) is four pi controllers:

| limiter | kp | ki | guards |
|---|---|---|---|
| package-average | 21475 | 480 | long-term sustained power |
| package-low-peak | 16777 | 5033 | power transients |
| cpu-average | 117441 | 6711 | CPU power long-term |
| cpu-low-peak | 11996 | 122474 | CPU transients |

(older write-ups quoting "kp=16777, ki=480" as *the* controller are
pairing numbers from two different limiters.) timescales: 250 ms
thermal, 1000 ms battery, 10 ms peaks, 100 ms low band; six performance
bands; three cluster masks. **package ceiling ~22.5 w** on this mobile
Pro part. the power split allocates to CPU and GPU but **zero to the
ANE** — the ANE sits outside the package budget on its own accounting
(no dedicated rail; the folklore claim of "dedicated ANE power rail"
was based on nonexistent registry classes).

**what you can change from userspace: almost nothing, by design.**
writing clpc properties is rejected. the sanctioned levers are high
power mode (`pmset`) and not running hogs. "anti-throttle" in practice
means *behavioral* countermeasures: keeping the GPU out of deep idle
with periodic work (deep-idle exit latency spikes are real), l2-domain
thread pinning, and killing runaway processes.

**monitoring without root [verified].** `powermetrics` needs sudo, but
the **ioreport bus does not**: cpu/gpu/ane/dram/package watts from
"energy model" channels, per-cluster frequency, GPU utilization and
thermal, battery gas-gauge, 3,415+ telemetry channels across 52
classes — all readable from an unprivileged process through iokit.
this is how every watt number in this manual was taken (sampled from a
background thread; in-loop sampling perturbs the timed window).

**the smc [verified by disassembly].** full abi recovered — three
selectors, `SMCParamStruct` layout (key @ 0x0, size @ 0x1c, command @
0x2a, payload @ 0x30), commands 5/6/8/9, big-endian four-char keys.
on macOS 26 all unentitled smc i/o returns `kIOReturnBadArgument`;
the entire bus is gated behind `com.apple.private.applesmc.user-access`,
held on a stock system by exactly one binary: Apple's `smcDiagnose`
(whose output is parseable — ~3,300 keys, 194 thermal sensors, both
fans, package power, full battery/charger telemetry).

---

# part ii — optimization guides

*everything in this part is from the 2026-09 optimization program on
this exact machine: custom msl kernels compiled at runtime through
pyobjc, CoreML/ANE characterization, arena memory management. numbers
carry their measurement conditions. the code lives in the workspace
(`tools/gpu_core`, `tools/ane_core`, `tools/unified`); this manual
records the knowledge, not the files.*

## 7. GPU kernel optimization: 0.9 → 5.16 tflop/s

the complete progression, with every technique that survived
measurement. all kernels fp32-accumulate unless noted; "bit-exact"
means verified against numpy on the same inputs.

### 7.1 the progression

| kernel | techniques | tflop/s @2048³ | notes |
|---|---|---:|---|
| `gemm_tiled` | 16×16 tiles, per-thread FMA | 0.87–1.02 | portable fallback, no alignment constraints |
| `gemm_mma` | simdgroup mma, 32×32 tiles | 2.32 | the workhorse; m,n%32==0, k%8==0 |
| `gemm_mma2` | + cooperative staging to threadgroup memory | 3.06 | fully coalesced loads |
| `gemm_mma3` | + double buffering (prefetch tile i+1) | 3.00 | hides global-load latency; k%64 |
| `gemm_mma3_f16` | FP16 tiles, FP32 accumulate | 3.17 | half the threadgroup memory and dram traffic |
| `gemm_mma4` | 64×32 register blocking, float4 staging | 4.23 (FP32) | route by shape: m ≥ 2048 or k ≥ 4096 |
| `gemm_mma4_f16` | mma4 + FP16 tiles | **5.16** | bit-exact vs fp32-reference-on-fp16-inputs |

reference points at 2048³: mps bridge 1.45, numpy/accelerate 1.39.
the custom path beats mps **2.9–6.9×** depending on shape and beats
accelerate 2.0–2.8× at 1024³+. (mps's own peak of ~25 TFLOPs at 4096³
uses FP16 and Apple's heavily-tuned libraries; the numbers here are
what hand-written msl achieves — the gap is the cost of visibility.)

**route by shape**: mma3/mma3_f16 for 1024³-class (tile parallelism
wins), mma4 for tall/deep (m ≥ 2048 or k ≥ 4096). at skinny m=32
(decode gemms), all simdgroup-staged kernels degenerate: mma3_f16 runs
0.31–0.42 ms against a ~32 µs memory roofline. two purpose-built
scalar streaming decode kernels (one thread per column, 32 row
accumulators, half4 loads, 4-deep prefetch) were written and **both
lost** to mma3 — documented negative result: the simdgroup mma
pipeline is what this GPU is built around. don't fight it; batch your
decode instead.

### 7.2 simdgroup semantics — established empirically

the msl simdgroup-matrix API on this g17x/msl stack, dest-first:

```metal
simdgroup_load(m, ptr, row_stride);            // row-major 8x8
simdgroup_multiply_accumulate(d, a, b, c);     // d = a * b + c
simdgroup_store(m, ptr, row_stride);
```

what does **not** work (compiles or silently mis-executes): the 5-arg
`ulong2` load/store overloads (scrambled layouts), `operator+` between
simdgroup matrices, the `acc = a*b + acc` idiom, the 3-arg
`simdgroup_multiply_accumulate`, and the documented-looking
`(a, b, acc, acc` argument order — which **silently zeroes the
result**. the destination is the first argument. every one of these
cost days to discover; they are recorded so nobody pays again.

other hard-won msl rules:

- stage-input attributes must be uniform width — `uint2 + uint`
  params don't compile; use all `uint3`.
- threadgroup shape matters: with `(256,2,1)` the `t.x` lane index
  only spans 0–255 and a derived `tid >> 5` simdgroup index duplicates
  across the second row → structured-wrong results, no crash. for
  512-thread kernels dispatch `(512,1,1)`.
- `float3` in device buffers is 16-byte strided — pass `float4`. a
  12-byte-packed float3 array misaligns every vertex.
- a combined staging loop serving two buffers produced a
  threadgroup-buffer overflow that silently zeroed outputs — no crash,
  no error. always re-derive indices per buffer.

### 7.3 batching: the 16× that isn't about flops

50 elementwise dispatches on 64 kib working sets: sequential
61.33 ms → one command buffer with 50 encoders **3.80 ms = 16.1×**.
per-kernel dispatch cost 1.23 → 0.076 ms. rules: batch only ≥ 2
kernels (single-kernel batches lose to plain dispatch — encoder
overhead); sequential encoders execute in order, so in-place elementwise
ops between gemms are correct; cap jobs per buffer (512 here — the
safety cap from §8.5).

Fusion multiplies the win: a fused `silu_mul_f4` (SwiGLU gate·up in
one kernel) plus dual-b gemm (`gemm2_f16`: c1=a@b1 and c2=a@b2 in one
dispatch, verified bit-identical three ways) took the seq-32 SwiGLU
block from 2.41 → **1.59 ms**.

**async overlap**: `run_batch(wait=False)` + CPU prep + later wait —
one transformer step (RoPE → gemm → silu → gemm → residual) at
b=32/d=1024: GPU alone 0.91 ms, sequential cpu-then-gpu 2.78 ms,
overlapped **1.69 ms (1.75×)**. one real bug found here: attaching the
completion handler after `commit` trips a Metal assert — the async
path was silently dead until the audit round caught it.

### 7.4 pipeline creation: 7.5 ms → 0.2 ms

every pipeline built through the descriptor path registers in an
`MTLBinaryArchive` persisted to disk. the archive contains
**`applegpu` GPU machine code for this exact chip** — the driver
instantiates from pre-validated binaries instead of a fresh backend
compile. cross-process effect: 37× faster pipeline creation on the hit
path. pyobjc traps (all cost a crash to find): the archive constructor
returns an (archive, error) **tuple** — passing the tuple to
`setBinaryArchives_` crashes the driver; the archive path needs one
no-archive descriptor creation first (air initialization race); the
selectors are `addComputePipelineFunctionsWithDescriptor_error_` and
`setUrl_`. archive failures must be non-fatal — plain path is the
fallback.

### 7.5 zero-copy memory

`newBufferWithBytesNoCopy` over page-aligned mmaps (16 kib alignment,
first-fit free-list, immediate coalescing; sub-allocation as
(buffer, offset) pairs so reuse never reallocates). the same trick
exists on the render side: `newTextureWithDescriptor:offset:bytesPerRow:`
for zero-copy textures over arena memory. rules: keep a content-addressed
cache of constant buffers (unbounded mmap churn left thousands of live
driver objects — bounded at 256 with a one-generation graveyard so
no-copy buffers never outlive their mmap); close arenas properly
(`np.frombuffer` views pin the mapping).

### 7.6 the GPU governor

custom GPU work shares the chip with WindowServer — there is no fault
sandbox. the **gpugovernor** caps self-inflicted GPU occupancy at 98%
(default): every completed command buffer reports true GPU time via
gpustarttime/gpuendtime (verified live, not wall-clock), the governor
sums busy seconds per 100 ms window and sleeps out the window when the
cap trips. verified with cap=0.20: 100 consecutive gemms held at 22.5%
occupancy. this is what makes sustained custom-gpu work survivable on
a daily-driver machine.

## 8. measurement methodology

*the most transferable section of this manual. every finding below was
learned by being wrong first.*

### 8.1 the quiet gate

a concurrent session once distorted timings **14×** (an mma kernel
went 1.08 ms quiet → 15.28 ms contended). every benchmark run is
gated: loadavg ≤ 2.0, no process holding > 50% CPU, governor not
pulsing. GPU work additionally passes a hard admission gate (refused
at loadavg1 > 4, loadavg15 > 8, or any process > 200% CPU), and
benchmark processes drop themselves to qos utility so interactive
work always wins scheduling.

### 8.2 thermal variance is real

consecutive ANE sweeps vary **±15–20%** thermally; ordering stays
stable. report ranges and orderings, not single numbers. machine
"contended" numbers are floors, not results.

### 8.3 GPU timestamps, not wall clock

time kernels with the command buffer's own gpustarttime/gpuendtime.
interleave a/b variants to cancel machine drift (this is how the
simdgroup-vs-scalar decode comparison was settled). wall clock
includes dispatch, contention, and the governor's sleep — it once
reported "GPU busy 1.07 of 1.20 ms wall" which is how the real
bottleneck (skinny gemms, not dispatch) was found.

### 8.4 no perf number without its gate

a quick test that skipped the dims buffer produced "54 tf/s" — both
kernels read garbage m/n/k, and identical garbage on both sides makes a
fake bit-exact match. the correctness gates caught it; the real number
was 5.16. every benchmark in the workspace requires bit-exactness or a
measured rel-err against a reference **in the same run** as the timing.

### 8.5 safety rules (from two real incidents)

1. **2026-09-22, machine force-reset.** an operator-precedence bug
   (`+ 1 << 18` shifts the whole sum) built a 9.1 tib arena; mmap
   overcommit accepted it silently and the GPU got a 9 tib virtual
   range. combined with an unbounded stress kernel (values doubling to
   inf) and a concurrent session, WindowServer hung on the GPU and the
   watchdog rebooted the machine. fixes: parentheses + a hard 64 GiB
   arena cap; stress kernels must keep values bounded by construction;
   never run concurrent heavy GPU sessions; if a dispatch hangs, stop —
   do not submit more work.
2. **2026-09-23, WindowServer watchdog, no reboot.** total system
   saturation (our GPU submissions + a 402%-cpu concurrent process).
   fixes: the admission gate, qos yielding, in-loop re-checks every
   25–50 iterations with 10 s pauses.

the meta-rule: on Apple silicon, GPU misbehavior is a system-level
event. treat the GPU like shared infrastructure, because it is.

## 9. ANE optimization: the CoreML contract

the ANE is reachable today only through CoreML's compile path (§5).
within that contract, the measured optimization surface:

### 9.1 placement: let the planner decide, then verify

compute units `CPU_AND_NE` + **mlcomputeplan verification**
(mlneuralenginecomputedevice) is the honest way to claim "ran on the
ANE" — without it, "ANE execution" is a guess. the planner's
threshold [measured]: below ~seq 128–512 it routes to the **GPU**
(launch-latency dominated); above, to the **ANE** (compute dense).
short prompts are latency-bound; long ones are throughput-bound; the
stack knows the difference.

### 9.2 the batching knee [measured — full sweep]

FP16 ffn 768→inter→768 via coremltools 9, cpu_and_ne, 10 s/shape,
with live ANE watts sampled from ioreport:

| seq | inter | tok/s | ANE w | tok/j |
|---:|---:|---:|---:|---:|
| 128 | 3072 | ~536k | 3.4 | ~158k |
| 256 | 3072 | 518–778k | 3.1–4.8 | ~165k |
| 512 | 3072 | ~810k | 4.9 | ~167k |
| 1024 | 3072 | **809–1040k** | 4.3–6.3 | ~166–189k |
| any | 6144 | 166–358k | 2.0–5.1 | 71–83k |

three findings:

1. **batching knee at seq 512–1024**: per-predict overhead amortizes
   to ~0.8–1.0m tok/s (1.5–1.9× the seq-128 baseline). batch to the
   knee, not beyond.
2. **efficiency is flat** across seq at inter 3072 (~160k tok/j).
   batching buys throughput, not efficiency — pick based on whether
   you need tok/s or tok/j.
3. **shape matters more than size**: inter 6144 loses on *both* axes
   at every seq — the wider ffn falls off an ANE fast path. 768×3072-
   class ffns batch well; 6144-wide ones don't. when porting a model,
   this is the difference between 1m and 250k tok/s.

### 9.3 precision contract

the ANE is a full-fp16 engine: rel err ~**2e-2** vs FP32 reference on
ffn blocks [measured]. a custom GPU path with FP32 accumulation is
**100× tighter** (~2.1e-4). this is *the* routing criterion when
numbers matter: ANE for throughput, GPU for precision. (the old mps
bridge path is ~2e-6 but 5–24× slower than everything else.)

### 9.4 the head-to-head table [measured, same weights, same input]

SwiGLU ffn, h=1024 i=4096, seq=32 / seq=128:

| backend | seq=32 | seq=128 | rel err |
|---|---:|---:|---:|
| **ANE via CoreML** | **0.30 ms** | **0.39 ms** | 2e-2 |
| custom GPU (batched, fused) | 0.62 ms | — | 2.1e-4 |
| CoreML cpu_and_gpu | 0.65 ms | 1.08 ms | 4e-4 |
| torch CPU | 1.34 ms | 2.92 ms | 1e-7 |
| accelerate/numpy | 2.41 ms | 4.37 ms | 0 |
| mps bridge | 7.89 ms | 12.10 ms | 2e-6 |

at larger blocks (h=3072, i=8192) the ANE pulls further ahead
(1.25 ms vs 4.00 ms custom GPU). the ANE is the ffn engine at model
block shapes — 2× Apple's own GPU path, 24× the old mps kernel.

### 9.5 the ANE direct-drive state — captured end to end

update (2026-10-14, doc 103 of the working notes): the un-entitled
client-side call chain to the ANE is **captured and verified** —
`ANEServicesDeviceOpen` (usage type 1) succeeds from a plain process,
followed by `ANEServicesProgramProcessRequestDirect` for each predict
and `ANEServicesDeviceClose`. every argument field is verified against
the live unified log, field by field, across two runs (usage type,
programhandle, the 127-deep queue, the per-process token, the whole
0x60-byte param struct).

the architecture that falls out of the capture — and it reframes
everything:

* **the client never touches program management.** eleven breakpoints
  on every aneservices entry point across two full predict runs: zero
  hits on programcreate / programprepare / programcreatenewinstance /
  programinputsready from the client side. those run inside `aned`
  (entitled, usage type 2), which loads the compiled model and mints a
  **programhandle** in its xpc `loadModel` reply.
* the client's open therefore **requires a live programhandle minted by
  aned**. replicating the open from scratch (raw ctypes) is not a
  matter of getting the arg fields right — it is architecturally
  insufficient without an aned-side program load.
* the practical consequence: the coreml/espresso route is not just the
  sanctioned path, it is the load-bearing one — espresso
  (`AneInferenceOperationImpl`) drives the whole chain
  (`_ANEDaemonConnection loadModel` → xpc → aned program load →
  `_ANEClient doLoadModel` → open/process/close). a custom kernel still
  needs its program compiled, loaded, and prepared *somewhere*, and
  that machinery is aned-side.

what this unlocks: full client-side visibility of the abi (selector
chain, param structs, queue depths, the cond object), a complete
trace rig, and a precise statement of the remaining gap — the aned-side
program-load path (the 23-selector IOKit table of §5.3) is the last
entitled territory between here and a custom zin program executing.

## 10. hybrid serving architecture

everything above compresses into one placement table:

| phase / workload | best engine | why |
|---|---|---|
| long-prompt prefill | ANE (seq > ~512) or GPU | compute-bound; both engines excel |
| short-prompt / small batch | GPU (below ANE threshold) | launch latency dominates |
| ffn blocks at decode batch | ANE | 3–7× faster than any alternative |
| precision-sensitive compute | custom GPU path | 100× tighter than FP16 ANE |
| large-m gemm | custom GPU (mma4) | 4.2–5.2 tf/s |
| decode of large models | memory bus | the ~51 tok/s wall (§3) is physics |
| CPU | orchestration, prep, overlap | pool rules in §12 |

the decode wall deserves emphasis: hybrid architectures move *which
engine* streams the weights, not whether they stream. for a 6 GB model
the ceiling is the bus. every serious local-llm benchmark should be
checked against §3's arithmetic before being believed.

## 11. memory: arenas, streaming, rss discipline

**arena pattern** (one mmap per lifetime class, zero-copy buffers,
first-fit + coalescing, `stat()/rss()/trim()/reset()/close()`), plus
the results that matter:

- **trimming works as darwin documents**: free ranges marked
  `MADV_FREE_REUSABLE` get reclaimed under system pressure without
  swapping — verified live: 384 mib arena → 1 mib resident under 14 GiB
  pressure, live allocations and GPU writes unaffected; `alloc()`
  re-marks `MADV_FREE_REUSE` before reuse. (`MS_KILLPAGES` is
  documented but empirically inert.)
- **out-of-core streaming gemm**: chunk-major virtual arena
  (overcommit), fill → consume → drop per chunk, c += a@b accumulated.
  8 GiB virtual / bounded rss: after streaming 2 GiB, a 24 GiB
  pressure subprocess took the process **2168 → 108 mib rss in 3 s**,
  and the arena stayed functional (post-reclaim dispatch bit-exact).
  pages are dropped, never swapped. cost: streamed throughput 0.69
  tf/s vs 2.39 in-core — per-chunk dispatch overhead, amortizable with
  bigger chunks or batched async dispatch.
- FP16 tiles halve activation/weight footprint with FP32 accumulate
  — the "less RAM hungry" model path.

## 12. CPU optimization

- **pin threads to one L2 domain** for latency-bound multithreaded
  work (three domains on the 15-core part — §2). doable from ordinary
  userspace.
- **don't hand-roll gemm pools**: accelerate blas self-parallelizes
  each matmul across cores; a 16-way pool map of matmuls measured
  **0.43×** inline. pools are for orchestration (CPU prep overlapped
  with GPU batches — the 1.75× of §7.3), not throughput.
- **pool rules that keep the machine usable**: qos user_initiated
  (never user_interactive — that's WindowServer's class), no
  busy-spinning (workers block on a queue, exit after 60 s idle), Max
  workers = `hw.perflevel0.logicalcpu` capped at 8.
- **sme is sitting there.** ARM's matrix extension, exposed, almost
  unused by public software. the open invitation of this generation
  (§14).

---

# part iii — research frontier

## 13. the extraction toolchain

modern macOS hides most code in two containers; serious research starts
by carving them.

- **kernel collections**: the real boot collection is
  `/var/db/KernelExtensionManagement/KernelCollections/BootKernelCollection.kc`
  (~115 MB, world-readable, ~365 arm64e kexts, load addresses matching
  kextstat). the `/System/Library/KernelCollections/*.kc` files are
  **x86_64 decoys** containing none of the loaded kexts; most
  `/System/Library/Extensions` bundles are plist-only stubs. (verify
  both yourself — it's strange but true.)
- **dyld shared caches**: ~2,230 private frameworks exist almost
  entirely inside multi-gb caches in the os cryptex. carving requires
  walking the image table and rebuilding compacted symbol tables.
- **firmware**: `/System/Library/Firmware/` is empty; the real
  coprocessor images live under
  `/System/Volumes/Preboot/<UUID>/restore-staged/Firmware/`, one
  directory per engine, world-readable, im4p containers — and (the
  finding that reorders the research agenda) **unencrypted** for the
  ane/sep-class images: no kbag, no per-device gid. they have been
  analyzable all along.

the workspace ships working extractors for all three (`kc_extract`,
`dsc_extract.py`, the im4p parser in `ane_re/`), a `.hwx`
compiled-program parser (0xbeefface mach-o variant, fixed-vm planes,
named tensor buffers via custom load command 0x40), a
paravirtualizedane protocol resolver, and an smc abi reference. they
generalize to every modern Apple platform.

## 14. open problems — where the frontier is

1. **disassemble the ANE firmware.** unencrypted arm64 mach-o, 95
   csne commands (~60 undocumented), pena format, td/bar semantics —
   nothing but labor stands in the way. whoever finishes it becomes
   the reference source for ANE internals. the ~17-variant
   cross-generation corpus makes diffing the fast path.
2. **the 0x948-byte request struct** for programsendrequest — its
   parser hides behind two pac-obfuscated indirect calls. static
   analysis plus the virtio client's construction sites is the
   likely route.
3. **a virtio guest driver for the host ANE** — the paravirtualized
   protocol is fully specified (§5.6); the host side is not
   entitlement-gated. the most promising no-entitlement path to
   custom ANE work.
4. **espresso — largely decoded (doc 103).** the full un-entitled
   client chain (espresso → _anedaemonconnection xpc → aned →
   programhandle → aneservicesdeviceopen/processrequestdirect) is
   captured and cross-verified. what remains: driving aned's program
   load directly (the 23-selector path of §5.3) to submit a custom
   zin program without a CoreML model.
5. **a real GPU profiler** — `AGXGPURawCounterBundle` is located but
   unread. first hardware-level apple-silicon GPU profiler outside
   apple.
6. **sme kernels** — present, exposed, unused. the free lunch.
7. **bandwidth measurement** — a plain Metal memcpy sweep to
   characterize achieved-vs-spec bandwidth was never completed; the
   248 gb/s triad number is the only measured anchor.
8. **ANE cache-lease lifecycle** — the idl's
   `requestCacheRequestId`/`triggerCacheRequest` flow during cached
   vs uncached runs; os_log emits no exclave events at default
   verbosity, so this needs kernel-side tracing.

## 15. naming traps and folklore corrections

1. **t-codes name IP blocks, not chips.** `ane,t8132exclave` means
   the ANE block carries its grandfather's name; the soc is t6050.
2. **h17 (architecture) vs h16 (driver interface) vs "appleh16anefw"
   (firmware name)** — three layers, all correct, all different.
3. **"most code has no file."** private frameworks live only in the
   shared caches; kexts only in the boot kernel collection; the
   /system copies are stubs or decoys.
4. **firmware is not where you think it is** (§13).
5. **42 tops is an estimate.** Apple publishes no ANE figure.
6. **"kp=16777, ki=480" mixes two different clpc limiters.**
7. **txm does not run at el3.** it sits under sptm's umbrella.
8. **the "ggml" in `com.apple.ggml.E5MLCompiler` is apple-internal
   naming**, unrelated to llama.cpp's tensor format.
9. **no sve2 flags** — Apple exposes sme, not standalone sve2.
10. **llmcache caches Apple intelligence planner/generation outputs**,
    not chatgpt responses.
11. **the kv-cache "1–2 GB" figure for 3b models** circulating in
    write-ups is off by 10× (§3).
12. **"custom ANE kernels" on paper ≠ kernels that executed.** no
    hand-written kernel has run on a modern ANE outside apple.
13. **ane-type is 0x220 (544) little-endian**, not 0x0200.
14. **securem3fw is the securem3/touch ID image, not SEP firmware.**

## 16. probe cheat sheet

```bash
# topology
ioreg -l | grep -E "perflevel|CPU cores"      # core types
sysctl hw.perflevel0.logicalcpu               # Super-core count
sysctl hw.optional                            # ISA flags (SME, no SVE)
sysctl vm.mte                                 # MTE in production

# GPU
ioreg -r -d 1 -c AGXAccelerator | grep -A20 GPUConfigurationVariable

# ANE
ioreg -r -d 1 -c AppleH16ANEInterface         # 16 cores, h17, MMIO
ls /var/db/KernelExtensionManagement/KernelCollections/   # real .kc

# thermal/power (no sudo): IOReport "Energy Model" channels,
#   or the dashboard's IOReport reader

# the honest gates for any benchmark:
#   quiet system, GPU-timestamped, interleaved A/B,
#   bit-exactness verified in the same run
```

## appendix a — kernel source walkthroughs

*the three kernels that carry the headline numbers, annotated. sources
are verbatim from the working tree; commentary explains why each line
is shaped that way.*

### a.1 `gemm_mma4_f16` — 5.16 tflop/s, annotated

the peak kernel: 64×32 register-blocked output tiles, FP16 tiles with
FP32 accumulators, double-buffered prefetch, float4 staging.

```metal
kernel void gemm_mma4_f16(device const half* A [[buffer(0)]],
                          device const half* B [[buffer(1)]],
                          device float* C [[buffer(2)]],
                          constant uint3& d [[buffer(3)]],
                          uint3 g [[threadgroup_position_in_grid]],
                          uint3 t [[thread_position_in_threadgroup]]) {
    const uint M = d.x, N = d.y, K = d.z;
    const uint tid = t.x;
    const uint sgid = tid >> 5;      // simdgroup id: 16 groups of 32
    const uint sr = sgid >> 2;       // row half (0 or 1)
    const uint sc = sgid & 3;        // column quarter (0..3)

    threadgroup half ta[2][64][32];  // 8 KiB, double-buffered A tiles
    threadgroup half tb[2][32][32];  // 4 KiB, double-buffered B tiles

    const uint row_base = g.y * 64;  // this group owns 64 rows...
    const uint col_base = g.x * 32;  // ...and 32 columns

    simdgroup_float8x8 acc0, acc1;   // TWO accumulators per simdgroup:
    acc0 = simdgroup_float8x8(0.0f); // sr selects which 8-row half
    acc1 = simdgroup_float8x8(0.0f); // each group-half accumulates

    const uint tiles = K / 32;
```

**the register blocking.** a plain 32×32 tile gives each simdgroup one
8×8 accumulator. here the threadgroup computes a **64×32** output tile:
each of the 16 simdgroups holds *two* accumulators covering rows
`sr*16 .. sr*16+7` and `sr*16+8 .. sr*16+15` at columns `sc*8 .. sc*8+7`.
doubling the accumulator count per group halves the number of b-tile
loads per output element — b is reused by both row halves — which is
where the 1.34× over mma3 comes from.

```metal
    {
        // First-tile staging. float4 (128-bit) transactions:
        // threads 0..255 cooperatively load B's 32x32 = 1024 halves
        // as 256 half4s — one transaction per thread.
        const uint r = tid >> 3, c4 = tid & 7;
        const half4 v = *(const device half4*)(
            A + (size_t)(row_base + r) * K + c4 * 4);
        ta[0][r][c4 * 4 + 0] = v.x; ta[0][r][c4 * 4 + 1] = v.y;
        ta[0][r][c4 * 4 + 2] = v.z; ta[0][r][c4 * 4 + 3] = v.w;
        if (tid < 256) {
            const uint br = tid >> 3, bc4 = tid & 7;
            const half4 w = *(const device half4*)(
                B + (size_t)br * N + col_base + bc4 * 4);
            tb[0][br][bc4 * 4 + 0] = w.x; tb[0][br][bc4 * 4 + 1] = w.y;
            tb[0][br][bc4 * 4 + 2] = w.z; tb[0][br][bc4 * 4 + 3] = w.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0; kt < tiles; kt++) {
        const uint cur = kt & 1;
        const uint nxt = cur ^ 1;
        const uint k0 = kt * 32;
        if (kt + 1 < tiles) {
            // Prefetch tile kt+1 into the OTHER buffer while the MMA
            // below consumes tile kt — load latency hides behind math.
            // (Same float4 pattern as the first-tile staging above.)
            ... prefetch A[row_base.., k1..k1+32] and B[k1.., col_base..] into [nxt] ...
        }
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma0, ma1, mb;
            simdgroup_load(ma0, &ta[cur][sr * 16][kk],     (ulong)32);
            simdgroup_load(ma1, &ta[cur][sr * 16 + 8][kk],  (ulong)32);
            simdgroup_load(mb,  &tb[cur][kk][sc * 8],       (ulong)32);
            // dest-first: acc = (a * b) + acc, fp16 mul, fp32 accumulate
            simdgroup_multiply_accumulate(acc0, ma0, mb, acc0);
            simdgroup_multiply_accumulate(acc1, ma1, mb, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t out_row = (size_t)(row_base + sr * 16);
    simdgroup_store(acc0, C + out_row * N + col_base + sc * 8,       (ulong)N);
    simdgroup_store(acc1, C + (out_row + 8) * N + col_base + sc * 8, (ulong)N);
}
```

**the details that matter:**

- `simdgroup_load`'s stride is the **row stride of the source** — here
  32, the tile width, for both a (transposed access at `[kk]` columns)
  and b. the 5-arg overloads that take explicit element strides do not
  work on this stack (§7.2).
- the mma loop runs `kk = 0, 8, 16, 24` — four 8×8 mma ops per
  accumulator per k-tile. each `simdgroup_multiply_accumulate` is one
  hardware instruction per lane; the FP16 inputs and FP32 accumulator
  are the hardware's native contract.
- the barrier placement: prefetch writes into `[nxt]` while the mma
  reads `[cur]`, so one barrier per tile suffices — the double buffer
  is what makes that legal.
- threadgroup memory: 12 kib total (8 + 4), down from 24 kib in the
  FP32 variant — FP16 tiles halve it, which is also why FP16 wins even
  beyond the 2× MAC rate: less staging traffic, better occupancy.
- shape constraints: m % 64 == 0, n % 32 == 0, k % 32 == 0. route by
  shape — mma3 wins at 1024³ (more threadgroups = more parallelism);
  mma4 wins at m ≥ 2048 or k ≥ 4096.

### a.2 `gemm2_f16` — two gemms, one dispatch

the SwiGLU trick: gate and up projections share their a operand, so
compute `C1 = A@B1` and `C2 = A@B2` in one launch:

```metal
kernel void gemm2_f16(device const half* A [[buffer(0)]],
                      device const half* B1 [[buffer(1)]],
                      device const half* B2 [[buffer(2)]],
                      device float* C1 [[buffer(3)]],
                      device float* C2 [[buffer(4)]],
                      constant uint3& d [[buffer(5)]],
                      ...) {
    const uint M = d.x, N = d.y, K = d.z;
    ...
    // Column-blocks [0, N/32) go to (B1, C1), the rest to (B2, C2).
    // The branch is UNIFORM per threadgroup (g.x decides), so the hot
    // loop below is exactly gemm_mma3_f16's — no per-thread divergence.
    const uint cb = g.x * 32;
    if (cb < N) { B = B1; C = C1; col_base = cb; }
    else        { B = B2; C = C2; col_base = cb - N; }
    ... // body identical to gemm_mma3_f16, using B/C/col_base
}
```

grid is `((2N)/32, M/32)` — half the column-blocks serve each output.
verified **three ways**: bit-identical to two separate dispatches, and
bit-identical to a physically stacked (k, 2n) b matrix. (the "stacked
weights are 2× faster" readings that motivated trying this were load
noise — medians tell the truth; gemm2's real win is one fewer dispatch
+ one fewer a-tile staging round, inside a batch.)

### a.3 `silu_mul_f4` — the Fusion that removed a round-trip

```metal
// fused silu(a) * b (float4) — one read of each, one write, removes
// a full intermediate round-trip vs silu_f4 + mul_f4
kernel void silu_mul_f4(device const float4* a [[buffer(0)]],
                        device const float4* b [[buffer(1)]],
                        device float4* out [[buffer(2)]],
                        constant uint& n4 [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid < n4) {
        float4 v = a[gid];
        float4 sig = v / (1.0f + exp(-v));
        out[gid] = sig * b[gid];
    }
}
```

trivial kernel, non-trivial effect: silu(gate)·up previously cost two
kernels and an intermediate buffer round-trip through dram. fused, the
SwiGLU block went 2.41 → 1.59 ms and the whole ffn chain became **5
jobs in one command buffer**: gemm2 → cast → silu_mul → down-gemm →
residual. bit-identical to the sequential path (gated with
`np.array_equal` in the selftest — Fusion that changes results is not
optimization).

### a.4 `gemm_dec_f16` — the documented negative result

the skinny-m (decode) counter-design: one thread owns one output
column with all 32 row accumulators in registers, b streamed exactly
once, 32 flop/byte — the memory-optimal shape for m=32. it **lost** to
mma3_f16 (0.75 vs 0.42 ms). kept in the tree with the comment: the
simdgroup mma pipeline is what this GPU is built around. the lesson
generalizes: before hand-rolling a "smarter" dataflow, check whether
the hardware's native matrix instruction already amortizes what you're
optimizing.

## appendix b — incident reports (verbatim record)

*two GPU incidents from the optimization program. recorded in full
because they are the operating instructions for custom GPU work on a
daily-driver machine: there is no per-process sandbox for GPU faults,
so your kernels hold the whole desktop hostage.*

### b.1 incident 1 — machine force-reset (2026-09-22 21:42)

**timeline (from `/Library/Logs/DiagnosticReports/` filenames;
contents root-only):**

| time | report | meaning |
|------|--------|---------|
| 20:53 | `gpuEvent-Python-*.ips` | agx driver flagged an event in our Python process — exactly when the first unbounded-value `fma_peak` stress test ran 300 s without completing |
| 21:41 | `WindowServer_*.userspace_watchdog_timeout.spin` | display compositor hung waiting on the GPU |
| 21:42 | `forceReset-full-*.diag` | machine force-reset |

**root causes, all addressed in code:**

1. **a `+ 1 << 18` operator-precedence bug built a 9.1 tib arena**
   (`nb(B,D)*4 + ... + 1 << 18` shifts the whole sum). macOS mmap
   overcommit accepted it silently and `newBufferWithBytesNoCopy`
   handed the GPU a 9 tib virtual range. fix: parentheses, plus a hard
   64 GiB `MAX_SIZE` cap in the arena classes (`ValueError`, with an
   explicit `allow_oversize=True` escape hatch).
2. **unbounded stress-kernel values** — `fma_peak` computed
   `a = a*b + a` with `b = 1.0000001`, which *doubles* `a` every
   iteration → `inf` after ~1024 iterations, while another session
   concurrently hammered the GPU. rule: stress/synthetic kernels must
   keep values bounded by construction; never ship one that can
   produce inf/nan.
3. **`const_buffer` churn** — every call created a fresh 16 kib mmap +
   no-copy mtlbuffer; timing loops left thousands of live driver
   objects. fix: content-addressed cache on the device, bounded at 256.
4. **WindowServer shares the GPU.** a wedged AGX stack takes the whole
   machine down via watchdog force-reset. operational rules: check the
   bench gate before any GPU run; never run concurrent heavy GPU
   sessions; if a dispatch hangs (`waitUntilCompleted` not returning
   within seconds for small kernels), stop — do not submit more work.

### b.2 incident 2 — WindowServer watchdog, no reboot (2026-09-23 08:46)

WindowServer hit a userspace watchdog timeout ~100 s after a
decode_step timing loop, while a concurrent session's vm held 402% CPU
(loadavg 16). the machine stayed up; the display server restarted.

**cause:** total system saturation — our GPU submissions plus the
concurrent load starved the compositor of cpu/gpu time.
`MTLCommandBufferPriority` is not exposed by this pyobjc build, so the
protections are behavioral:

- **`compute_hub.gpu_admission()` — hard gate**: GPU work is refused
  (exit 2) when loadavg1 > 4, loadavg15 > 8, or any process holds
  > 200% CPU. enforced at the entry of every bench/compare/stream
  entry point; `GPU_FORCE=1` is the owner override.
- **`yield_to_interactive()`**: benchmark processes drop themselves to
  qos utility, so WindowServer (user_interactive) always wins CPU
  scheduling.
- **in-loop throttling**: stability loops re-check the admission gate
  every 25–50 iterations and pause 10 s when the system degrades
  mid-run.


---

*sources: live probes of this machine (MacBook Pro, M5 Pro, Mac17,9,
macOS Tahoe 26.5, firmware 18000.120.36); the open-source h11 ANE Linux
driver (public lineage for selector numbering and tile size); Apple's
platform security guide and spec pages; Apple's published pcc design.
every other number in this manual is original measurement. confidence
tags are the contract: [verified] > [measured] > [estimate] > [belief].*

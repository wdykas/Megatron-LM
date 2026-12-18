# Green contexts and the shortcut MoE router

Both Green and NIXL run the shortcut MoE router on the expert stream. Green has twice as many decode replicas on the same 64 GPUs. That helps when enough requests are generating at once. **We have yet to show a consistent end-to-end Green win on live SWE-bench Verified.** Two effects matter. Local prefill delays the decoder on the same GPU and the wait spreads across EP32. Separately, time spent in sandbox tools changes the number of requests that reach the GPUs.

[Latest results](#matched-native-mtp-replay) · [Router comparison](#does-moving-the-router-help) · [Current issues](#current-issues) · [Future directions](#future-directions)

## What runs on each stream

In [ShortcutMoEBlock._forward_inference_overlap](../megatron/core/models/hybrid/shortcut_block.py), the main stream makes the shortcut input ready and records an event. The expert stream waits on it, then runs router preprocessing, dispatch, grouped experts and combine. The main stream runs the mixer and shared expert before joining the expert stream. Co-resident prefill uses a side stream within the worker's current SM partition. Decode and disaggregated workers use their expert partition. No GPUs are set aside for experts alone.

## Does moving the router help?

**Yes for decode in this EP8 Green test.** The measured live runs all used shortcut MoE overlap. We isolated router placement separately on the same eight GB200 GPUs with TP4, EP8 and MTP2. The control ran router preprocessing on the main stream and signaled the expert stream afterward. The other variant signaled before router preprocessing. Dispatch, expert compute and combine stayed on the expert stream in both variants.

| Fixed-work metric | Main-stream router | Expert-stream router | Time change |
|---|---:|---:|---:|
| Full decode span | 3,024.07 ms | 2,875.70 ms | −4.91% |
| Mean step gap | 4.901 ms | 4.661 ms | −4.91% |
| Mean of episode p90 step gaps | 5.586 ms | 5.371 ms | −3.86% |
| Prefill service | 37.180 ms | 37.174 ms | −0.02% |
| Prefill planning through collection | 41.653 ms | 41.994 ms | +0.82% |

Both variants used 12 measured episodes of 3,716 output tokens each. All 288 prefill waves per variant passed the matching checks, including generated token IDs, log probabilities and decode offsets. The expert-stream variant reduced decode span in all 12 pairs. Mean prefill service was nearly unchanged. With both lanes prefilling at once, service took 2.03% longer.

Keep the expert-stream router for the next comparison. This was a synthetic test with separate service starts in one order. Reverse the order and repeat at EP32 before extrapolating. Both architectures can use this optimization, so it does not establish a Green advantage over NIXL.

[EP32 with MTP2](#live-ep32-with-mtp2) · [EP8 with MTP off](#green-vs-nixl-with-mtp-off) · [MTP effect on each system](#with-and-without-mtp)

## Matched native MTP replay

### EP8 prefill and EP32 decode with group activity tracking

We ran NIXL first, then Green on the same 64 GB200 GPUs. Both used Nemotron 4 Nano on live SWE-bench Verified with TP4, greedy MTP2, MXFP8, BF16 combine and native MTP replay. Green shared all 64 GPUs across two EP32 decode groups. NIXL allocated 32 GPUs to each phase. Green checked whether the wider decode group was busy before letting a locally idle EP8 prefill group use the full GPU.

Greedy MTP2 describes the two draft tokens. Both systems sampled target tokens at temperature 1 and top-p 0.95. The verifier compared each draft with the sampled target. Even when both systems start with the same tasks, the generated answers and subsequent tool calls can differ.

Each window counts raw generated tokens over 150 seconds. Latencies are in milliseconds. Mean generating is the average number of concurrent requests between first token and completion. The last column counts tool commands stopped after the deadline and grace period. We retained all tool time inside the scoring window.

| Agents | System | Tokens/s | TTFT median / p90 | TPOT median / p90 | Mean generating | Tool ms per start | Stopped tools |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32 | Green | 4,920.2 | 88.36 / 137.34 | 1.928 / 2.212 | 9.0 | 1,281 | 0 |
| 32 | NIXL | 5,004.6 | 92.33 / 146.14 | 1.892 / 2.148 | 9.3 | 1,171 | 0 |
| 64 | Green | 8,688.9 | 98.03 / 156.91 | 2.045 / 2.366 | 17.1 | 1,378 | 1 |
| 64 | NIXL | 9,744.6 | 104.14 / 172.42 | 2.082 / 2.389 | 19.3 | 1,220 | 0 |
| 100 | Green | 13,293.0 | 103.77 / 180.49 | 2.177 / 2.551 | 27.7 | 1,483 | 0 |
| 100 | NIXL | 13,717.8 | 112.07 / 198.78 | 2.283 / 2.671 | 30.3 | 1,220 | 0 |
| 150 | Green | 18,270.2 | 122.46 / 219.88 | 2.358 / 2.720 | 41.2 | 1,513 | 3 |
| 150 | NIXL | 18,482.5 | 126.37 / 227.00 | 2.978 / 3.436 | 52.4 | 1,365 | 0 |
| 200 | Green | 23,073.0 | 152.28 / 312.63 | 2.534 / 2.960 | 56.3 | 1,636 | 4 |
| 200 | NIXL | 21,148.4 | 145.73 / 287.61 | 3.235 / 3.706 | 66.6 | 1,499 | 0 |
| 250 | Green | 26,306.7 | 212.37 / 548.48 | 2.738 / 3.252 | 69.9 | 1,581 | 3 |
| 250 | NIXL | 22,170.2 | 153.77 / 340.64 | 3.209 / 3.654 | 69.6 | 2,038 | 4 |

Positive throughput changes and negative latency changes favor Green. The last column compares Green with the highest audited NIXL rate at each load, including EP8 decode. All other changes use this allocation’s NIXL measurements.

| Agents | Paired throughput | TTFT median / p90 | TPOT median / p90 | Throughput vs fastest NIXL |
|---:|---:|---:|---:|---:|
| 32 | -1.69% | -4.30% / -6.03% | +1.89% / +2.97% | -21.76% |
| 64 | -10.83% | -5.87% / -8.99% | -1.78% / -0.96% | -19.10% |
| 100 | -3.10% | -7.41% / -9.20% | -4.66% / -4.51% | -17.84% |
| 150 | -1.15% | -3.09% / -3.14% | -20.84% / -20.84% | -10.38% |
| 200 | +9.10% | +4.50% / +8.70% | -21.67% / -20.12% | -11.99% |
| 250 | +18.66% | +38.11% / +61.01% | -14.69% / -11.01% | -11.73% |

Green produced fewer tokens per second at 32 through 150 agents and more at 200 and 250. It remained below the fastest historical NIXL throughput at all six loads. The 250-agent run also spent 457 ms less in tools per start on Green. Tool waits change how often agents send prompts, so this pair alone cannot isolate the benefit of group activity tracking.

At 64 agents Green had lower median and p90 TTFT and TPOT, but averaged 17.1 generating requests against 19.3 for NIXL. Green spent an extra 158 ms in tools per request start. Tool intervals lasting at least 30 seconds accounted for 142 ms of that difference. We counted 21 such intervals on Green and six on NIXL. Only time inside the scoring window contributed.

At 250 agents Green took 58.6 ms longer to return the first token at the median and 207.8 ms longer at p90. For requests in each system’s 45th to 55th percentile of first-token latency, Green averaged 63.7 ms longer from client start to engine submission, 5.8 ms less from submission to the first raw token and 0.8 ms more for delivery. The first interval includes transport, queueing and prompt processing. We have not isolated those costs yet.

### Where the slowest requests waited at 250 agents

In two 64-GPU Nano MTP2 comparisons with TP4, EP8 prefill and EP32 decode, Green spent 84–86% of the time to first token on its slowest requests **before the frontend submitted the prompt**. After routing, Green reached the first raw token sooner on average in both comparisons. The client, HTTP transport, queueing and prompt processing all contribute to the first interval. These clocks cannot separate them.

Each row selects the slowest 10% of requests in that run by TTFT. The four stage columns and total are means in milliseconds for that subset. The p90 column gives the threshold for entering it.

| Run order | System | TTFT p90 | Before submission | Routing | Route to first raw token | Delivery | Mean TTFT in slowest 10% |
|---|---|---:|---:|---:|---:|---:|---:|
| NIXL first | Green | 548.5 | 672.9 | 0.5 | 98.0 | 15.0 | 786.4 |
| NIXL first | NIXL | 340.6 | 338.3 | 0.6 | 238.6 | 12.8 | 590.3 |
| Green first | Green | 601.5 | 755.0 | 0.6 | 117.0 | 23.4 | 896.0 |
| Green first | NIXL | 520.8 | 558.6 | 0.6 | 211.2 | 20.9 | 791.3 |

The jobs used different revisions and saw different prompts and tool durations. With all other measured times held fixed, removing the entire route-to-first-raw interval from each Green request would still leave p90 TTFT at 474 ms in the NIXL-first run and 499 ms in the Green-first run. Earlier replies can change subsequent arrivals, so this calculation only illustrates the scale of the delay.

### Paired checks at 64 and 100 agents

Each pair used one allocation of 64 GB200 GPUs for both systems, with a separate 150-second scoring window per load. Green shared all GPUs. NIXL split them evenly between prefill and decode. Both used TP4, EP32 in both phases, greedy MTP2, native replay, MXFP8 grouped experts and BF16 combine. Live agent responses and tool calls vary between runs. Each comparison below uses the NIXL run from the same allocation.

**Green first**

| Agents | System | Raw tokens/s | Median TTFT (ms) | p90 TTFT (ms) | Median TPOT (ms) | p90 TPOT (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Green | 8,367 | 103.50 | 162.57 | 1.997 | 2.291 |
| 64 | NIXL | 9,065 | 110.39 | 178.38 | 2.027 | 2.295 |
| 100 | Green | 12,248 | 114.26 | 176.70 | 2.144 | 2.464 |
| 100 | NIXL | 13,084 | 119.45 | 199.43 | 2.215 | 2.568 |

| Agents | Green tokens/s change | TTFT median / p90 change | TPOT median / p90 change | Mean requests generating, Green / NIXL | Tool ms per request started, Green / NIXL |
|---:|---:|---:|---:|---:|---:|
| 64 | -7.69% | -6.24% / -8.87% | -1.49% / -0.19% | 15.82 / 17.70 | 1,590 / 1,291 |
| 100 | -6.39% | -4.35% / -11.40% | -3.21% / -4.05% | 24.88 / 27.92 | 1,481 / 1,345 |

Green lost raw throughput at both loads despite lower latency across all four measurements. The p90 TPOT difference at 64 agents was only 0.004 ms. Fewer requests were generating at once on Green. At 64 agents, an average of 22.1 Green agents and 16.1 NIXL agents were in tool calls lasting over three seconds. At 100 agents those counts were 32.9 and 27.5. The time breakdown describes this pair. It cannot isolate a server effect from changing agent trajectories or tool latency. The raw rates include the full scoring window.

**NIXL first**

| Agents | System | Raw tokens/s | Median TTFT (ms) | p90 TTFT (ms) | Median TPOT (ms) | p90 TPOT (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Green | 9,401 | 104.99 | 161.31 | 2.058 | 2.392 |
| 64 | NIXL | 8,485 | 108.96 | 222.16 | 2.039 | 2.394 |
| 100 | Green | 13,496 | 117.50 | 192.81 | 2.193 | 2.517 |
| 100 | NIXL | 13,323 | 127.88 | 229.70 | 2.285 | 2.686 |

| Agents | Green tokens/s change | TTFT median / p90 change | TPOT median / p90 change | Mean requests generating, Green / NIXL | Tool ms per request started, Green / NIXL |
|---:|---:|---:|---:|---:|---:|
| 64 | +10.79% | -3.64% / -27.39% | +0.92% / -0.07% | 18.33 / 16.97 | 1,267 / 1,321 |
| 100 | +1.29% | -8.12% / -16.06% | -4.04% / -6.30% | 28.12 / 29.23 | 1,249 / 1,295 |

When NIXL ran first, Green won raw output at both loads and all four latency measures at 100 agents. At 64, Green’s median TPOT was 0.92% higher and the p90 difference was under 0.002 ms.

**Across both orders**, dividing total Green tokens by total NIXL tokens over equal windows gives +1.24% at 64 agents and -2.51% at 100. The throughput winner changed in both cases. Green had lower median and p90 TTFT in all four pairs. The same server code ran in both orders, so these runs alone cannot attribute the throughput swing to an optimization.

The best previous NIXL runs with EP32 decode used EP8 prefill and reached 9,810 and 14,865 tokens/s at 64 and 100 agents. Both exceed Green’s best rates in these two pairs. Those earlier runs used different software and agent trajectories and are separate performance targets.

**What changed between the two run orders**

Raw throughput equals the average number of requests generating multiplied by tokens/s per generating request. The latter is a window average and differs from the reciprocal of median TPOT. Positive changes favor Green in the throughput columns.

| First system | Agents | Raw tokens/s change | Mean requests generating change | Tokens/s per generating request, Green / NIXL | Change per generating request |
|---|---:|---:|---:|---:|---:|
| Green | 64 | -7.69% | -10.62% | 528.8 / 512.1 | +3.27% |
| NIXL | 64 | +10.79% | +8.00% | 512.9 / 500.0 | +2.58% |
| Green | 100 | -6.39% | -10.89% | 492.3 / 468.7 | +5.05% |
| NIXL | 100 | +1.29% | -3.79% | 480.0 / 455.9 | +5.29% |

In both Green-first tests, about 11% fewer requests were generating at once. Green produced more tokens per generating request per second in all four windows. That advantage could not make up the difference in active requests in the first pair.

At 64 agents in the Green-first run, 24 Green tool calls took over 30 seconds. For five of them, the same command on the same task returned identical output in under 10 seconds during the paired NIXL run. This small matched sample shows that tool time can vary even when the command and output match. The measurements retain all tool waits and every output token in the scoring window.

**Green local MTP setup**

| Agents | System | Raw tokens/s | Median TTFT (ms) | p90 TTFT (ms) | Median TPOT (ms) | p90 TPOT (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Green | 9,521 | 101.52 | 159.19 | 2.044 | 2.349 |
| 64 | NIXL | 9,186 | 111.89 | 181.27 | 2.074 | 2.369 |
| 100 | Green | 12,720 | 113.20 | 184.70 | 2.168 | 2.493 |
| 100 | NIXL | 14,204 | 128.63 | 210.35 | 2.278 | 2.685 |

| Agents | Green tokens/s change | TTFT median / p90 change | TPOT median / p90 change | Mean requests generating, Green / NIXL | Tool ms per request started, Green / NIXL |
|---:|---:|---:|---:|---:|---:|
| 64 | +3.64% | -9.26% / -12.18% | -1.46% / -0.86% | 18.37 / 18.25 | 1,259 / 1,191 |
| 100 | -10.45% | -11.99% / -12.19% | -4.84% / -7.14% | 26.26 / 31.44 | 1,274 / 1,155 |

Green ran first. For single-prompt prefills, Green reused the local hidden states and token mapping when preparing the MTP draft. Both systems used the same two-token lookahead. The comparison includes all tool calls and the original output token counts.

| Agents | Tokens/s per generating request, Green / NIXL | Change per generating request | Change in mean requests generating |
|---|---:|---:|---:|
| 64 | 518.3 / 503.3 | +2.99% | +0.63% |
| 100 | 484.4 / 451.7 | +7.24% | -16.49% |

At 64 agents, Green had 3.64% more throughput and lower median and p90 TTFT and TPOT. At 100, it still had lower latency and generated 7.24% more tokens per second per active request. With 16.49% fewer requests generating at once, total throughput fell 10.45%. Green spent more time in tool calls per request start and produced fewer output tokens per start in that window.

This comparison includes both systems end to end. It cannot isolate the effect of local MTP setup from the variation in agent responses and tool calls.

### Initial six-load sweep

**17 December 2026.** Both systems used native MTP prefill graph replay on the same 64 GB200 GPUs. This experiment used TP4, EP32 in both phases, greedy MTP2, FlashInfer MXFP8 grouped experts and BF16 combine. NIXL ran first on a 32/32 split. Green shared all 64 GPUs and used gather and broadcast for the prefill scheduling vote. These are experimental builds. The shared source branch does not include every optimization under test.

Only **32 agents** passed both arms in this initial sweep. Green generated **1.82% fewer tokens/s**. Median and p90 TTFT improved 7.53% and 10.54%, while median and p90 TPOT worsened 3.57% and 4.07%. All 36 ranks in the nine Green TP groups that received prompts in this window replayed the native graph. The remaining groups still joined expert collectives.

| Agents | System | Raw tokens/s | Median TTFT (ms) | p90 TTFT (ms) | Median TPOT (ms) | p90 TPOT (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 32 | Green | 4,427 | 88.36 | 134.77 | 1.924 | 2.178 |
| 32 | NIXL | 4,509 | 95.56 | 150.64 | 1.858 | 2.093 |

**64 agents, diagnostic only.** Green failed the original sandbox cleanup check after all 5,789 calls completed. A separate read-only check found no survivors. The run remains excluded from rankings. Green had 15.01 calls generating on average versus 15.73 for NIXL. Commands consumed 1,886 versus 1,542 ms per model request started. Both the generated responses and the tool workloads varied. We kept the full 150-second scoring window.

| Agents | System | Raw tokens/s | Median TTFT (ms) | p90 TTFT (ms) | Median TPOT (ms) | p90 TPOT (ms) |
|---:|---|---:|---:|---:|---:|---:|
| 64 | Green, excluded | 8,021 | 96.36 | 155.19 | 1.984 | 2.275 |
| 64 | NIXL | 8,164 | 105.45 | 182.81 | 2.007 | 2.287 |

### NIXL throughput targets

Green stopped after 64 agents. NIXL completed all six loads. These NIXL rates are below the historical best at each load. The older runs used different software and live trajectories. They remain throughput targets. Use the same-run measurements above to compare architectures.

The fastest EP8 run at 32 agents used 24 prefill GPUs and 40 decode GPUs. The other NIXL records in this table used 32 GPUs per phase.

| Agents | Initial EP32/32 | Best with EP32 decode (prefill/decode EP) | Best EP8/8 |
|---:|---:|---:|---:|
| 32 | 4,509 | 5,622 (8/32) | 6,289 |
| 64 | 8,164 | 9,810 (8/32) | 10,740 |
| 100 | 12,341 | 14,865 (8/32) | 16,180 |
| 150 | 15,355 | 18,593 (32/32) | 20,387 |
| 200 | 19,723 | 22,942 (32/32) | 26,216 |
| 250 | 22,722 | 27,875 (8/32) | 29,803 |

[Raw rates and all four latency metrics](green-context-native-replay.csv) include the latencies from each historical peak-throughput run.

### Throughput records across EP widths

These are the highest measured rates on live SWE-bench Verified for Nemotron 4 Nano with 64 GB200 GPUs, TP4, greedy MTP2 and MXFP8. Each row uses the latency from the run that set its throughput record. NIXL used EP8 for both phases with the GPU splits above. Green used all 64 GPUs for both phases. All rates count generated tokens at the frontend over 150 seconds.

The two Green columns group runs by decode EP. EP8 decode used EP8 prefill. EP32 decode used EP8 prefill at 32, 200 and 250 agents and EP32 prefill elsewhere.

| Agents | NIXL tokens/s | Green EP32 tokens/s | Green EP8 tokens/s | EP32 gap | EP8 gap |
|---:|---:|---:|---:|---:|---:|
| 32 | 6,289 | 5,556 | 6,429 | -11.65% | +2.23% |
| 64 | 10,740 | 9,521 | 11,756 | -11.36% | +9.45% |
| 100 | 16,180 | 13,606 | 16,095 | -15.91% | -0.53% |
| 150 | 20,387 | 18,808 | 20,064 | -7.74% | -1.58% |
| 200 | 26,216 | 25,048 | 24,612 | -4.46% | -6.12% |
| 250 | 29,803 | 28,574 | 28,601 | -4.12% | -4.03% |

Green EP8 led on throughput at 32 and 64 agents. Both Green widths trailed the fastest NIXL rate at 100 through 250 agents. **Green’s p90 TPOT was higher than NIXL’s in every row at both widths.** These records span different software revisions, tool timings and generated responses. Use the paired runs above to compare systems on one allocation.

| Agents | Green decode EP | TTFT median / p90 vs NIXL | TPOT median / p90 vs NIXL |
|---:|---:|---:|---:|
| 32 | 32 | -7.34% / -13.74% | +8.69% / +13.21% |
| 32 | 8 | +1.69% / -4.93% | +5.78% / +7.99% |
| 64 | 32 | -20.47% / -21.38% | +5.77% / +6.03% |
| 64 | 8 | -4.53% / -5.52% | +2.38% / +5.35% |
| 100 | 32 | -2.64% / -8.92% | +12.52% / +11.41% |
| 100 | 8 | -13.75% / -12.54% | +0.49% / +3.63% |
| 150 | 32 | +10.61% / +11.34% | +14.23% / +6.65% |
| 150 | 8 | -1.66% / -2.76% | +11.59% / +15.78% |
| 200 | 32 | -14.72% / -8.96% | +9.81% / +11.01% |
| 200 | 8 | -14.29% / -20.53% | -2.22% / +6.31% |
| 250 | 32 | -9.73% / +7.73% | +17.71% / +20.26% |
| 250 | 8 | -9.66% / -7.53% | +1.80% / +14.89% |

### What the timing tests showed

In an eight-GPU TP4 EP8 test, reusing each rank's local hidden rows for eligible single prompts reduced mean time from prefill planning through result collection from 42.02 to 37.62 ms (−10.47%). That interval includes the forward pass and MTP work. The KV cache stays on the same GPUs. The injected prompts requested a single output token while long decodes ran alongside them. All 44,592 timed output token IDs matched. Full decode time changed by −0.27% and p90 decode step time by +0.35%. Live EP32 impact remains unverified.

A separate eight-GPU Nsight Systems test showed slower decode steps at both ends of prefill. Relative to nearby quiet steps, the two profiled ranks took about 1.0–1.1 ms longer at entry and 1.3 ms longer at completion. About 0.75–0.86 ms of the excess occurred between GPU operations while the next launch had yet to be submitted, outside measured CUDA API calls. These intervals can include Python work and waiting for peers. The trace does not establish a single cause.

Giving prefill the entire GPU cut planning through collection time by 18.01% but worsened p90 decode step time by 9.79%. Reusing idle prefill setup changed full decode time by only −0.15%. Neither experiment warrants changing the default.

### Why concurrent prefills can cost less

On 16 GB200s running Nano MXFP8 with MTP2, two independent EP8 prefill groups shared an EP16 decoder. Each of the four TP4 lanes kept generating. The injected prompts ended after one token, so they never joined the decoder. This isolates how much prefill interferes with existing requests.

| Prefill timing | Extra time over 42 decode steps vs quiet |
|---|---:|
| One group, averaged across sides | 4.64 ms |
| Both groups starting together | 4.88 ms |
| Starts three decode steps apart | 6.38 ms |
| Starts eleven decode steps apart | 9.80 ms |

The same two prompts cost 4.93 ms more on average when separated by eleven steps. Simultaneous starts were faster in 44 of 48 matched windows. A decoder waiting for its slowest lane can absorb two slow lanes in the same interval. Delaying an already queued request to create that overlap would add waiting time.

We checked whether the router could send new work to a decoder group already affected by prefill, without waiting. We screened for prompts with at most one advertised prefix block and an alternative EP32 group that had dispatched prefill in the last 15 ms. Only 16 of 4,317 starts at 64 agents and 23 of 6,089 starts at 100 agents were candidates in the live traces. Even those candidates might lose cache reuse. Keep prefix affinity and release ready work promptly.

### What waits at handoff

The KV cache stays in place. The decoder still has to notice that prefill finished and admit the request. Across four rank traces, Nsight Systems showed one nonblocking decoder query on a prefill event and no identified blocking decoder wait on a prefill event. Six events had unknown sources. A separate EP32 host trace measured 3,788 completions. The first opportunity to poll came a median 1.46 ms later, with p90 of 3.81 ms. Existing requests can keep decoding during this interval. Counting it all as GPU idle time would overstate the throughput opportunity.

### MTP2 decoder experiments

These eight-GPU Green tests used Nano MXFP8, TP4, EP8 for both roles, two continuous decodes and greedy sampling. Each experiment compared 32 episodes in eight alternating ABBA and BAAB blocks, with 24 injected prefill waves per episode. Negative values mean less time. Each row measures a separate change against its own control.

| Change | Full decode span | Mean episode p90 step gap | Mean episode p99 step gap | Prefill service |
|---|---:|---:|---:|---:|
| Fuse verification after sampling | −0.91% | −1.44% | −3.06% | +0.80% |
| Combine four result transfers into one with fused verification enabled | −0.42% | −1.18% | −1.78% | −1.81% |
| Write draft positions directly with fused verification enabled | −1.49% | −2.04% | −2.98% | +0.10% |

Combining transfers reduced the full decode span in all eight blocks, from 2,351.77 to 2,341.85 ms on average. Having the verifier write draft positions directly saved a second pass and reduced the span in all eight blocks of a separate run, from 2,414.56 to 2,378.54 ms.

We then tested both changes together with sampled targets at temperature 1 and top-p 0.95. Both arms used fused verification and two greedy drafts. Outputs, handoffs and positions matched. The full span fell in seven of eight blocks. The median block change was −0.95%. The change in mean duration was −3.03% (7,285.67 to 7,065.10 ms). Large stalls in both arms made the mean sensitive to two blocks, which changed by −17.89% and +4.62%. All episodes count. Mean episode p90 step gaps fell 1.81%. The two synthetic continuations accepted about 17% of drafts compared with about 85% on live SWE, so these numbers are a weak predictor of the live gain.

### Replaying long SWE histories

We compared all three decoder changes together against stock Green on the same 16 GB200 GPUs. Nano used TP4, EP8 prefill, EP16 decode, MXFP8, two greedy drafts and target sampling at temperature 1 and top-p 0.95. The modified service ran first. Each service replayed the same 5,914 recorded requests, 1,840,923 output tokens and inter-request pauses. We fixed lengths and replayed the original next prompts without executing tools. Generated token IDs could differ.

**TPOT improved while fixed-window throughput fell slightly.** These two cohorts ran through the full 75–225 second window. The arrows show stock → modified. Latencies are in milliseconds.

| Replay workers | Raw generated tokens/s | TTFT median | TTFT p90 | TPOT median | TPOT p90 |
|---:|---:|---:|---:|---:|---:|
| 8 | 1,780.59 → 1,774.57 | 60.20 → 59.35 | 88.47 → 88.18 | 1.580 → 1.552 | 1.817 → 1.769 |
| 16 | 2,436.26 → 2,424.71 | 65.26 → 66.36 | 105.99 → 112.01 | 1.620 → 1.584 | 1.874 → 1.812 |

Only one worker in each cohort remained active at 225 seconds in both runs. The 25-worker cohort finished before 225 seconds in both runs. Across that entire workload, the rate rose 0.62% (4,067.40 → 4,092.53 tokens/s). Median and p90 TTFT went from 73.01 and 109.25 to 72.01 and 109.17 ms. Median and p90 TPOT went from 1.759 and 2.067 to 1.716 and 1.979 ms.

The modified decoder had emitted 1,736 more tokens by 75 seconds in the 16-worker run. It was four tokens ahead by 225 seconds. The difference of 1,732 fewer tokens during the window accounts for the 0.47% loss. In a separate repeat of the unchanged decoder on the same histories, the 8- and 16-worker window rates differed by 1.18% and 0.45% respectively. Two control runs give a sense of variability but cannot establish a confidence interval.

This single paired run isolates a decoder change within Green. It cannot establish a gain over NIXL or predict live agent throughput. The verifier changes can also apply to NIXL.

### Sending the next graph size earlier

On a steady decode step, each rank already knows how many rows it needs before sampling. We tested sending the request at that point and reading the group maximum at the usual time. Every rank still uses the agreed shape. This lets message delivery overlap the two draft passes.

The separate Green experiment used eight GB200s, Nano MXFP8, TP4, EP8 for both phases, greedy MTP2, fused verification and 768 synthetic prefill waves. Each of eight blocks included all four settings once. The control used the same instrumented receiver and all ranks sent after drafting.

| Change from control | Full decode span | Mean episode p90 step gap | Mean episode p99 step gap | Prefill service |
|---|---:|---:|---:|---:|
| Send early on all eligible ranks | −1.98% | −1.28% | −5.70% | −1.71% |
| Send from one rank per TP4 group | −0.67% | −0.02% | −1.85% | −1.71% |
| Combine both changes | −1.83% | −1.17% | −5.08% | −1.50% |

Early sends alone shortened the full span in all eight blocks. The first nine decode steps from each prefill release saved 118 µs per step on average, compared with 36 µs at steps 18 through 20. The early saving exceeded the later saving in every block. This suggests that overlapping the messages helps most when a prefill starts. Check the effect at EP32 with the standard receiver and real session histories.

These changes could also help NIXL. The synthetic step gaps measure decoder timing. The live comparison still needs request-level TPOT, TTFT and raw generated tokens per second with the same optimizations available to both systems.

## Live EP32 with MTP2

**Earlier asymmetric experiment.** Hybrid MoE inference on 64 GB200s, TP4, EP32 for both phases, greedy MTP2, FlashInfer MXFP8 grouped experts, BF16 combine. Green shares 64 GPUs. NIXL splits 32 for prefill and 32 for decode. We ran NIXL first with the original prefill path, then Green with experimental MTP prefill graph replay. This is a development snapshot. The graph optimization was asymmetric, so this run alone cannot establish an architecture advantage.

Rates are raw generated tokens per second over seconds 75–225. Latency columns show Green relative to NIXL. Negative latency changes favor Green. [Full measurements](green-context-measurements.csv) include p50 and p90 in milliseconds.

| Agents | Green | NIXL | Rate gap | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---:|---:|---:|---:|---:|
| 32 | 5,466 | 5,447 | +0.4% | −11.7% / −19.0% | +1.1% / +2.7% |
| 64 | 7,454 | 9,627 | −22.6% | −15.5% / −18.8% | −2.7% / −1.4% |
| 100 | 10,813 | 14,356 | −24.7% | −23.2% / −37.3% | −8.3% / −12.3% |
| 150 | 16,429 | 18,193 | −9.7% | −13.6% / −11.3% | −25.1% / −27.0% |

At 32, Green responses were 16.8% longer on average. The throughput edge is too small to rely on. At 100, Green averaged 21.8 simultaneous generations vs 31.9 on NIXL. Tool commands consumed 1,662 vs 1,097 ms of agent time per request started. Slower commands persisted on matched tasks and turns. Lower offered load can reduce latency and throughput together. We have no evidence establishing the cause of the tool slowdown. All time remains in the measured rates.

A Green client failed to drain at 200. All 18,514 completed call lengths reconciled with server responses, but one phase ledger was missing. At 250 the NIXL client drain failed and Green never ran. Neither point is scored here. In a separate earlier EP32 run with the original prefill path on both sides, Green was within 1.2% on rate from 64 through 200 agents. Keep both results in view when assessing repeatability.

## Green vs NIXL with MTP off

These are the historical **EP8** controls with speculative decoding disabled. Both layouts use 64 GB200 GPUs and TP4. Each latency cell shows **Green / NIXL** in milliseconds. Positive rate gaps favor Green. Lower TTFT and TPOT are better.

| Agents | Green tok/s | NIXL tok/s | Rate gap | Median TTFT | p90 TTFT | Median TPOT | p90 TPOT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4,002 | 4,090 | −2.2% | 92.5 / 95.0 | 162.0 / 160.2 | 3.731 / 3.733 | 4.153 / 4.094 |
| 64 | 7,686 | 7,566 | +1.6% | 104.4 / 99.2 | 215.1 / 187.5 | 3.825 / 3.817 | 4.560 / 4.256 |
| 100 | 11,268 | 11,469 | −1.8% | 112.0 / 117.6 | 254.0 / 295.2 | 3.915 / 3.971 | 4.628 / 4.729 |
| 150 | 15,903 | 15,347 | +3.6% | 105.7 / 100.6 | 177.9 / 158.6 | 4.006 / 4.374 | 4.386 / 4.673 |
| 200 | 20,376 | 18,066 | +12.8% | 122.0 / 111.9 | 229.3 / 192.1 | 4.215 / 4.518 | 4.809 / 4.730 |
| 250 | 23,839 | 23,361 | +2.0% | 147.4 / 133.3 | 335.6 / 256.7 | 4.521 / 4.641 | 5.174 / 4.900 |

Green generated more tokens per second at 64, 150, 200 and 250 agents. At 200 it delivered 12.8% higher throughput and 6.7% lower median TPOT. Median TTFT increased by 10.1 ms and p90 TPOT increased by 0.079 ms. At 32 and 100 agents NIXL led on throughput. Separate live trajectories make small gaps hard to distinguish from run-to-run variation.

![Throughput and median latency for Green and NIXL at EP8 with MTP off](green-context-mtp-off.png)

## With and without MTP

The matched historical controls use **EP8**, TP4 and the same 64-GPU Nano layout. The only recorded server argument change was adding `--num-speculative-tokens 2`. Each cell shows raw tokens/s with MTP off → MTP2. The two groups of runs (32–100 and 150–250 agents) used the same archived server code but different live trajectories. No validated EP32 MTP-off control is available.

| Agents | Green off → MTP2 | Change | NIXL off → MTP2 | Change |
|---|---:|---:|---:|---:|
| 32 | 4,002 → 5,462 | +36.5% | 4,090 → 5,705 | +39.5% |
| 64 | 7,686 → 10,889 | +41.7% | 7,566 → 10,740 | +41.9% |
| 100 | 11,268 → 15,707 | +39.4% | 11,469 → 16,180 | +41.1% |
| 150 | 15,903 → 20,064 | +26.2% | 15,347 → 20,387 | +32.8% |
| 200 | 20,376 → 24,612 | +20.8% | 18,066 → 26,216 | +45.1% |
| 250 | 23,839 → 28,601 | +20.0% | 23,361 → 29,803 | +27.6% |

MTP2 reduced median TPOT by 35–47% on Green and 38–51% on NIXL. Median TTFT increased 29–53% and 28–88% respectively. At 100 agents, Green went from 3.91 to 2.23 ms per output token and from 112 to 151 ms to first token. This comparison does not predict the magnitude of the change at EP32.

## Where time goes and what to test

- **Slow arrivals.** A 1,531-token prefill added 13.1 µs to the local main path per sampled SSM layer across 72 waves on eight GPUs. The SSM stage added 3.25 µs, shared expert and surrounding work 3.27 µs, gather and scatter 3.11 µs together and projections 2.90 µs together. A separate three-layer trace showed a peer spending about 23 µs longer in dispatch, with only 0.64 µs extra in expert compute. These times overlap. The measurements support targeting local contention before replacing expert collectives.
- **Idle decoders.** In an eight-GPU test one lane decoded while the other's prefill ran. Skipping idle local base work while retaining all 28 expert exchanges cut full decode span 1.66% and p99 step gap 9.07%. An alternating test matched 32 replies and 608 tokens. At EP32, 58/58 sampled groups at 32 agents and 0/45 at 200 were eligible in an earlier live run. Check the benefit under real EP32 demand.
- **Paired cached prompts.** Two cached prompts finishing together can require five MTP graph segments. Warming the missing layout saved about 8 ms per such wave on eight GPUs without concurrent decode. It applies to both systems. At 150 agents only about 10% of waves looked eligible in this trial.
- **EP32 decode timing.** On a fixed 32-session replay, all 32 GPUs recorded 47,950 active decode intervals. Relative to quiet steps matched by graph size, real request count, count changes and CPU preparation, a prefill start added 2.53 ms on 1,759 matched steps (62% coverage). Ongoing prefill added 0.62 ms on 18,869 steps (100% coverage). The latter accounted for 11.73 seconds of excess time. This is an association within Green. It does not predict the benefit of removing a kernel.
- **Prompt intake.** Across 2,052 submissions separated from their neighbors by at least 20 ms, the maximum host scheduling gap over three steps grew 0.09 ms per 1,000 input tokens. Test packed token frames on both systems while preserving cache hashes. The larger frames can cost more to transport.

## Current issues

**How far does interference spread across EP32?** At 64 agents, median time per streamed response chunk was 4.64 ms across 109 calls with no estimated prefill in their EP group and 5.36 ms across 2,047 calls with estimated prefill only on peer lanes (+15.5%). These frontend measurements include scheduling and delivery. A separate analysis pooled 52 quiet GPU intervals matched on decode shape, activity and similar cache pressure. The median paired difference was 0.029 ms in Green’s favor.

| What we see | What remains uncertain |
|---|---|
| A prompt on one TP4 lane delays local decode work. Other lanes spend longer in the next expert exchange. | How much comes from bandwidth, execution-unit contention or synchronization at EP32? Device timings on two EP8 layers cannot separate those causes. |
| Green has more decode replicas but often fewer requests actively generating. At 100 agents in the earlier asymmetric run, the difference was about ten simultaneous generations. | How much of the raw rate gap persists when both systems receive the same requests at the same times? |
| At low load, idle decode lanes still run local model work. At high load most lanes are busy. | Can a cheaper idle path help low-load TPOT without slowing the first request after an idle period? |
| MTP2 improves generation speed but increases median TTFT in both EP8 layouts. | How much comes from prompt processing, draft initialization and waiting for synchronized peers? The matched MTP comparison does not cover EP32. |

## Future directions

In priority order, with one change per comparison.

1. **Check whether the throughput lead repeats.** The two matched runs above changed throughput winner when the order changed. Repeat both orders at 64 and 100 agents and retain the fastest tuned NIXL baseline. Pair the live results with fixed work to separate server timing from response length and tool time.
2. **Reduce local decode interference before the next expert exchange.** Start in [the shortcut block](../megatron/core/models/hybrid/shortcut_block.py) and [SSM inference](../megatron/core/ssm/ssm_inference.py). Time the local SSM update, output projection, TP scatter and shared expert during the same prefill. Repeat the isolated router comparison at EP32 with every downstream operation fixed. Require a shorter full decode round and lower p90 TPOT, since a smaller dispatch interval alone can mean the wait moved.
3. **Skip local work on idle lanes at 32–100 agents.** In [the dummy base forward](../megatron/core/inference/text_generation_controllers/text_generation_controller.py), keep every metadata exchange, routed expert and combine in order. An initial MTP-only shortcut on eight GPUs preserved 32 alternating replies and 608 tokens. Check transitions back to active decode, KV offsets and MTP acceptance at EP32. Measure idle graph use per lane and time to first token after idle. Reject the shortcut if it delays returning requests.
4. **Protect remote decoders when prefill is narrower than decode.** In [the scheduler](../megatron/core/inference/coresident/sm_scheduler.py), use recent [EP activity](../megatron/core/inference/engines/dynamic/loop.py) to avoid giving prefill the entire device while remote EP32 peers are decoding. Treat cached activity only as a scheduling hint. It cannot decide whether to skip a collective. Compare EP8 prefill with EP32 decode against EP32 for both phases.
5. **Reduce high-load prefill fallbacks on both systems.** At 150–250 agents, count actual [MTP commit](../megatron/core/inference/text_generation_controllers/mtp_controller_mixin.py) graph hits and misses by segment count. Test cached prompt pairs with and without padding. Include capture time and memory. Keep additional layouts only when they improve end-to-end latency or throughput.

**What we would defer.** Splitting every routed layer into early and late expert calls added roughly 17 µs on the slowest simulated owner in a separate grouped-kernel replay, before extra communication. A second call per layer needs a way to avoid that overhead. Likewise, narrowing prefill alone leaves the EP32 decode synchronization intact.

**Decision rule.** At each of 32, 64, 100, 150, 200 and 250 agents, compare against the fastest valid disaggregated configuration for that load. Report raw generated tokens/s and median and p90 TTFT and TPOT together. A throughput gain with a latency loss is a tradeoff. An incomplete or unmatched run leaves the question open.

## Interpretation

These are experimental observations on development builds. The graph replay and idle-lane experiments described here are separate from the integration code. Live sessions include time spent executing tools. Request lengths, cache reuse and concurrent generation differ between runs. We count generated tokens in the scoring interval, including partial requests. For latency we take the median and 90th percentile of requests started in that interval. TPOT excludes the first token and single-token outputs.

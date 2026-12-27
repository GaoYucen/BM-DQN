# Data & Benchmark Protocol

## Dataset Source

This project uses the public [Huawei-East-1](https://github.com/huaweicloud/VM-placement-dataset/tree/2a04fcb21a58c1442b4668bf31dba6fd285fc9dd/Huawei-East-1) trace published by Huawei Cloud under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [upstream license](https://github.com/huaweicloud/VM-placement-dataset/blob/main/Huawei-East-1/LICENSE) and [repository](https://github.com/huaweicloud/VM-placement-dataset) for usage terms and citation of VMAgent (Sheng et al., 2021).

Run `python -B prepare_data.py --download` to fetch `Huawei-East-1.csv` (241,743 events, 125,430 creations). The script verifies the SHA-256 checksum after normalizing line endings:

| Variant | SHA-256 |
|---|---|
| Upstream CRLF | `6af6517cee18a185b00096d43387e7a0ef847366aecd6aef70a04f56cc6809c8` |
| Normalized LF | `1399233c7fa167aeac6f8bff2b14e7761f573f66ae1e99718be17316175420cb` |

## Evaluation Setup

- **Cluster**: 5 or 10 servers, 2 NUMA nodes per server, 40 CPU cores and 90 GB memory per NUMA node. VMs with `memory >= 16 GB` split evenly across both NUMA nodes of one server.
- **Splits**: zero-based event ranges `[10000, 105000)` for training, `[105000, 150000)` for validation (351 starts), and `[150000, 241743)` for testing (818 starts), with stride `100` and horizon `10,000` (see `src/design.json`).
- **Episode rule**: each window starts from an empty cluster, replays events in order, releases only VMs created in that window, and terminates at the first infeasible creation.
- **Burst 352/4 workload**: keeps the first 352 creations in each split unchanged, then resizes the first 4 creations in each subsequent block of 352 to 64 cores and 128 GB (updating matching deletions in memory while preserving VM IDs, arrival times, and lifetimes).
- **Training**: 192 episodes per seed (`11, 29, 47`), alternating burst-10, raw-5, burst-10, and raw-10; checkpoints are saved every 32 episodes and selected by validation placement count.

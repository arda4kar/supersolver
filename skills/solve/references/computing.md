# IT, cloud and computer engineering

Column 2 names the type; run `describe` on it before writing the spec.

| The user says | Type | Note |
|---|---|---|
| Which servers, how many, which container where? | `placement` | requests, not limits; leave headroom in the node size |
| Reserved instances, savings plans, spot | `cloud_commitment` | feed hourly usage, better a forecast than last month |
| How many workers, threads, connections, pods for a latency target? | `queue` | use the peak hour; the service level field answers "95 % under 200 ms" |
| Request passes several services | `queue_network` | open network; for retries, timeouts or bursts use `simulation` |
| How far does the system scale? Is the algorithm O(n log n)? | `scalability` | needs measurements at 5 or more load levels |
| Cache size and policy | `cache` | a real trace beats a Zipf assumption |
| Tasks with dependencies on several processors, CI pipeline, data pipeline | `task_graph` | includes transfer times |
| Will the periodic tasks meet their deadlines? | `real_time` | rate monotonic, deadline monotonic, EDF |
| Traffic over links, bandwidth, where to add capacity | `multicommodity_flow` | "balance" minimizes the busiest link |
| Split a graph, shard tables, cluster services | `graph_partition` | |
| Truth table, simplify a Boolean condition | `logic_minimize` | |
| Availability target such as 99.95 % | `system_reliability`, `redundancy` | correlated outages (same zone, same deployment) break the independence assumption |
| Did the release change the metric? | `ab_test`, `causal_effect` | |
| Unusual log or metric values | `anomaly`, `control_chart` | |
| Tune parameters with slow benchmarks | `blackbox` | set max_evals |
| Compiler flags, configuration rules, test-case selection, timetables | `constraint`, `set_cover` | |

Typical chain for a cloud bill: `forecast` the load, `queue` for instances per hour that hold the latency target, `placement` for the machine mix,
`cloud_commitment` for what to reserve. For a service level objective, state the percentile, the window and the load.

Shortest path, spanning tree and maximum flow are exact and fast even with 100,000 links; do not use a heuristic there.

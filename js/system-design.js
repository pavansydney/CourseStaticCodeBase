// Original explanations and exercises grounded in DDIA, first edition (2017).
/* global courseData */

courseData.systemDesignFoundations = [
    {
        number: "System Design · Module 1",
        title: "Reliable, Scalable, Maintainable Systems",
        description: "DDIA chapter 1: define workloads, reason about faults, and measure latency before choosing architecture.",
        duration: "45 min",
        lessons: "6 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Reliability", "Faults and failures", "Workload parameters", "Tail latency", "Fan-out", "Operability", "Simplicity", "Evolvability"],
        detailedDescription: "Start with the properties a data system must preserve, not a list of products. Source: Martin Kleppmann, Designing Data-Intensive Applications, O'Reilly, first edition (2017), chapter 1, printed pp. 3-23. All explanations, diagrams, and exercises here are original teaching material; the book is the reference, not reproduced course text. Reading estimates exclude practice.",
        learningGuide: {
            prerequisites: "Know that a client sends a request to a server and that a database stores records. A percentile describes the fraction of observations below a latency threshold.",
            setup: "Use paper and a calculator; no account or paid infrastructure is needed. Read DDIA chapter 1, printed pp. 3-23. All traffic numbers below are exercise assumptions, not benchmark results; use decimal GB and 86400 seconds/day.",
            workedExample: {
                problem: "Design a note service for 100000 daily users creating 2 notes and reading 20 notes each day. Each new note occupies 1000 bytes. Assume a 10x peak factor and a read p95 objective of 200 ms.",
                steps: [
                    "Scope create, read, and list-own-notes. Require authorization and durable acknowledged writes; exclude collaboration and search. These decisions determine what failure means to a user.",
                    "Writes: 200000/day divided by 86400 = 2.31/s average, 23.15/s peak. Reads: 2000000/day = 23.15/s average, 231.48/s peak. New raw data is 0.2 GB/day, or 6 GB/30 days before indexes, backups, and replication.",
                    "Begin with an API and transactional storage. Measure the read latency distribution at the proposed peak, including slow requests, and test recovery from a database restart before adding shards or a cache."
                ],
                expected: "A workload sheet and a small initial design with measurable latency, durability, and recovery goals. The estimate sizes a test; it does not prove capacity or justify distributed storage."
            },
            practice: {
                task: "Recalculate the note-service load for 1000000 users. Then evaluate a page that waits for all 100 independent backend requests, each with a 1% probability of exceeding 200 ms.",
                cases: [
                    { input: "1000000 users; same activity, payload, and 10x peak factor", expected: "23.15 average/231.48 peak writes/s; 231.48 average/2314.81 peak reads/s; 2 GB/day, 60 GB/30 days raw." },
                    { input: "100 independent calls; each is slow with probability 0.01; page waits for all", expected: "Probability of at least one slow call is 1 - 0.99^100, approximately 63.4%; individual p99 does not become page p99." }
                ],
                hint: "Count daily operations first. For fan-out, calculate the probability that every call is fast; independence is an explicit simplifying assumption.",
                solution: "At ten times the users, operation rates and raw growth rise tenfold. Load-test the entire path, not just a database query. The fan-out page is slow unless all calls are fast, so 1 - 0.99^100 is about 0.634. Real dependencies may have correlated failures and different distributions. Reduce fan-out, serve partial results where allowed, or bound work with deadlines; do not report average latency as proof of a percentile objective."
            },
            interview: {
                question: "Why can a service remain unreliable even after adding more machines?",
                answer: "Extra machines can tolerate some hardware faults, but do not remove shared software bugs, overload, or operator mistakes. They also add coordination and operations. Identify failure domains, practice recovery, and measure user-visible behavior; capacity and reliability are different goals."
            },
            readiness: ["Compute average and peak rates with units and state which storage overheads were excluded.", "Explain a fault that does not cause service failure and a correlated fault that defeats replication."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Start with Data-System Properties",
                content: `Learning Objective: turn an open-ended design prompt into observable requirements.
Core Theory: reliability means continuing to provide the promised behavior despite specified faults. Scalability concerns how a system handles growing load. Maintainability concerns the people who operate and change it. A database, cache, search index, and message system may together deliver one application, so their boundaries must not hide correctness requirements.
Worked Example: a note service must acknowledge a save only under its stated durability policy. A fast response that loses the note violates the contract; a deliberately rejected request during an outage is a different outcome.
Practice: specify read freshness, acknowledged-write durability, and an excluded feature for this service. State how each requirement will be tested.
Recap:
- Define behavior before products.
- Separate measured goals from assumptions.
Source: DDIA, first edition, chapter 1, printed pp. 3-23.`
            },
            {
                title: "Lesson 2: Faults Are Not the Same as Failures",
                content: `Learning Objective: identify which faults your design can tolerate.
Core Theory: a fault is a component departing from its specification; a failure is the system failing to deliver its promised service. Hardware redundancy may survive a disk fault. A deployment bug that corrupts every replica is correlated and bypasses that protection. Human errors call for reversible changes, validation, and recovery tools, not only more servers.
Worked Example: an API replica crashes while another serves traffic. If requests are rerouted within the contract, the component fault did not become service failure. If both replicas share a bad configuration, redundancy may not help.
Practice: build a three-row fault table for a disk loss, a bad release, and an accidental deletion. For each, specify detection, containment, and recovery.
Source: DDIA, first edition, chapter 1, printed pp. 3-23.`
            },
            {
                title: "Lesson 3: Describe Load, Not Just User Count",
                content: `Learning Objective: derive a workload model from user behavior.
Core Theory: daily active users alone do not determine resource demand. Read/write ratio, payload size, cache hit rate, relationship fan-out, and skew can dominate. Average rate estimates establish a baseline; peak shape and bursts determine stress tests. State whether storage numbers include indexes, replicas, and retention.
Worked Example: 200000 notes/day at 1000 bytes produces 0.2 GB/day of new raw data. Reading a note 20 times does not create 20 stored copies. A celebrity with millions of followers changes feed fan-out even if total users stay constant.
Practice: compare two feeds with equal daily requests but different maximum follower counts. Identify a load parameter that makes their write paths different.
Source: DDIA, first edition, chapter 1, printed pp. 3-23.`
            },
            {
                title: "Lesson 4: Tail Latency and Queueing",
                content: `Learning Objective: interpret latency distributions under realistic load.
Core Theory: response time includes queueing and other waiting, not only execution time. p50 describes the median; p95 and p99 expose slower requests that averages hide. As utilization grows, queueing can increase sharply. Test clients must keep generating the intended load rather than waiting for each slow response and accidentally reducing offered traffic.
Worked Example: 100 independent calls, each slow 1% of the time, make an all-results page slow about 63.4% of the time. This is a probability exercise, not a measured production guarantee.
Practice: choose whether a profile page may omit a slow recommendation panel. Explain how that changes the latency contract and user-visible result.
Source: DDIA, first edition, chapter 1, printed pp. 3-23.`
            },
            {
                title: "Lesson 5: Scale Only the Bottleneck",
                content: `Learning Objective: explain a scaling choice using a measured workload.
Core Theory: scaling up gives one machine more resources; scaling out distributes work across machines. Neither is universally superior. Stateful data introduces replication, placement, and coordination costs. Stateless request handling is often easier to distribute, but the storage path may remain the limiting resource.
Diagram (Mermaid):
flowchart LR
A["Workload assumptions"] --> B["Measure full request path"]
B --> C["Identify bottleneck"]
C --> D["Change one resource or design"]
D --> E["Retest latency and correctness"]
Worked Example: if note reads spend most time waiting on storage, doubling API workers can increase pressure without improving latency. Measure query shape and indexes first.
Practice: propose one experiment that would distinguish API CPU saturation from storage queueing.
Source: DDIA, first edition, chapter 1, printed pp. 3-23.`
            },
            {
                title: "Lesson 6: Design for the Next Operator",
                content: `Learning Objective: make a system understandable and changeable.
Core Theory: operability needs useful diagnostics, safe routine actions, and recovery procedures. Simplicity reduces accidental complexity through clear abstractions; it does not mean ignoring real requirements. Evolvability makes later changes possible without replacing everything. Reliability must include the ability to restore service and verify data, not merely detect an alarm.
Worked Example: record which deployment and schema version wrote a malformed note, provide a reversible rollout, and rehearse restoring a backup to an isolated environment. Monitoring without an actionable recovery path leaves operators stranded.
Practice: write a one-page restart runbook with entry conditions, verification steps, and a rollback boundary. Ask another learner to follow it on paper.
Source: DDIA, first edition, chapter 1, printed pp. 3-23.`
            }
        ]
    },
    {
        number: "System Design · Module 2",
        title: "Data Models, Indexes, and Storage Engines",
        description: "DDIA chapters 2-3: choose relational, document, or graph models and explain B-tree, LSM, and analytical storage trade-offs.",
        duration: "60 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Relational and document models", "Graph relationships", "Declarative queries", "LSM trees", "B-trees", "Indexes", "OLTP and OLAP", "Column storage"],
        detailedDescription: "Choose a representation from access patterns, then understand what the storage engine must do to serve it. Source: Designing Data-Intensive Applications, first edition (2017), chapters 2-3, printed pp. 27-64 and 69-104. Product examples in the reference describe their historical context; this course teaches mechanisms rather than claiming current vendor behavior.",
        learningGuide: {
            prerequisites: "Complete module 1. Know a row, a field, a primary identifier, and a read versus write. A join combines related records; an index is an additional access structure.",
            setup: "Use paper or optional local SQL tooling. Read DDIA chapters 2-3, printed pp. 27-64 and 69-104. No database install is required for the trace; all costs are qualitative unless explicitly counted.",
            workedExample: {
                problem: "Model an order containing two products when product names can change. Support order history, current catalog lookup, and a daily revenue report without silently rewriting past purchases.",
                steps: [
                    "Separate product identity from presentation. Store product_id for current catalog joins and an explicit name_at_purchase and price_at_purchase snapshot in each order item.",
                    "Use orders(order_id, customer_id, created_at) and order_items(order_id, product_id, quantity, price_at_purchase, name_at_purchase). An index on (customer_id, created_at) supports one customer's ordered history; it does not efficiently support every query on created_at alone.",
                    "Revenue reporting scans many rows and aggregates amounts. Keep checkout's short transactions distinct from analytical scans; a derived warehouse or column-oriented representation may help once volume and freshness requirements justify it."
                ],
                expected: "A model that preserves purchase facts while allowing the current catalog to evolve. Explain the deliberate snapshot duplication and distinguish transaction-oriented reads from analytical aggregation."
            },
            practice: {
                task: "Trace an LSM-style key through three immutable sorted runs, newest first: run 3 has a tombstone for k, run 2 has k=v2, run 1 has k=v1. Then choose an index order for customer-scoped order history.",
                cases: [
                    { input: "Lookup k across tombstone, v2, v1; older runs still exist", expected: "k is absent. The tombstone suppresses older values and cannot be dropped while those values can still reappear." },
                    { input: "WHERE customer_id=42 ORDER BY created_at; proposed index (customer_id, created_at)", expected: "The leading equality key narrows the customer range and the next key orders their history; assess actual plans and workload before promising a speedup." },
                    { input: "Filter only created_at using the same composite index", expected: "It is not generally an efficient single time range because customer_id is the leading key; consider a separate index for this access pattern." }
                ],
                hint: "Deletion is a version of a key, not permission to ignore it. Composite keys are ordered by the leftmost field first.",
                solution: "Read the newest applicable key version and treat its tombstone as absence. During compaction, remove older versions together; retain the tombstone until no older stored value can be resurrected, respecting the engine's replication/retention rules too. For customer history, (customer_id, created_at) matches equality then ordering. Every extra index has write and storage cost. Measure the query plan, selectivity, and write overhead rather than equating more indexes with a better design."
            },
            interview: {
                question: "Is an LSM tree always better for writes and a B-tree always better for reads?",
                answer: "Those are useful tendencies, not universal guarantees. LSM compaction introduces write, read, and space amplification; B-trees update pages and often use a write-ahead log. Cache behavior, payloads, compaction policy, concurrency, and latency tails change outcomes. Benchmark the actual workload and durability configuration."
            },
            readiness: ["Explain when duplicated data is an intentional historical fact and when it creates an update-consistency problem.", "Trace an update and deletion through sorted runs and compare their cost with page-based indexing."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Relational or Document?",
                content: `Learning Objective: choose a model from relationships and access patterns.
Core Theory: relational data separates entities and combines them through joins. Documents can provide locality when one aggregate is normally read together. One-to-many relationships often fit documents; many-to-many relationships and independently updated shared entities complicate embedding. Schema-on-read still has a schema in application assumptions and does not make incompatible data harmless.
Worked Example: an order can contain its items, but copying the current supplier address into every product document makes a supplier update a many-record consistency problem. A purchase-time shipping address is different: it intentionally records history.
Practice: model customers sharing organizations. Identify which facts should be referenced and which snapshots must remain unchanged.
Source: DDIA, first edition, chapter 2, printed pp. 27-64.`
            },
            {
                title: "Lesson 2: Graphs and Declarative Queries",
                content: `Learning Objective: distinguish a query's meaning from its execution plan.
Core Theory: graph models make edges first-class, helping when traversal across varied relationships is central. Declarative languages describe the desired result and let an optimizer choose execution. They do not eliminate the need to understand cardinality, indexes, and expensive traversals. SQL, graph queries, and logic-based queries emphasize different representations of related facts.
Worked Example: finding colleagues connected through employers and locations is a relationship traversal. Searching every possible path without a depth limit may be expensive or unbounded on cycles.
Practice: define whether a recommendation includes direct colleagues only or paths up to three edges, whether repeats count, and how cycles are handled. Compare this with a simple customer-to-orders join.
Source: DDIA, first edition, chapter 2, printed pp. 27-64.`
            },
            {
                title: "Lesson 3: From an Append Log to an Index",
                content: `Learning Objective: understand why storage needs access structures.
Core Theory: appending key-value records makes writes straightforward, but reading the latest value by scanning the entire log grows with file size. An in-memory hash index can map keys to the newest offsets. Old overwritten records consume space, so segment compaction retains only needed versions. Hash indexes are poor fits for ordered range scans and require a memory budget.
Worked Example: append k=blue at offset 10 and k=green at offset 50. The index must point to 50. Compacting the segment may retain only green, but crash recovery must rebuild or restore the index correctly.
Practice: trace a crash after appending a record but before updating the in-memory index. Explain why recovery cannot trust only volatile state.
Source: DDIA, first edition, chapter 3, printed pp. 69-104.`
            },
            {
                title: "Lesson 4: SSTables, LSM Trees, and Tombstones",
                content: `Learning Objective: trace updates through sorted immutable storage.
Core Theory: an LSM-style engine buffers writes in a memtable, normally with a durable log, then flushes sorted runs to disk. Reads search relevant newer state before older runs. Compaction merges sorted runs and removes obsolete versions. A tombstone records deletion until older values can no longer reappear. Bloom filters can rule out some absent-key searches; a positive result does not prove presence.
Diagram (Mermaid):
flowchart LR
A["Write plus durable log"] --> B["Memtable"]
B --> C["Sorted run"]
C --> D["Compaction with older runs"]
Worked Example: a tombstone in a newer run hides k=v1 in an older run. Discarding only the tombstone resurrects k.
Practice: explain the trade-off between frequent compaction and the number of runs a read may examine.
Source: DDIA, first edition, chapter 3, printed pp. 69-104.`
            },
            {
                title: "Lesson 5: B-Trees and Crash Recovery",
                content: `Learning Objective: compare page-based updates with log-structured storage.
Core Theory: B-trees organize key ranges into fixed-size pages and keep tree depth bounded. A lookup follows page references; inserts may split full pages. Updating pages in place needs a crash-recovery protocol, commonly a write-ahead log that is durable before corresponding page changes. Copy-on-write is another approach, not a reason to skip consistency between pages.
Worked Example: splitting a full leaf changes the leaf and parent references. A crash after only one change must not leave the key range unreachable. Recovery is part of the write algorithm, not an optional backup feature.
Practice: compare point reads and sustained inserts for B-tree and LSM designs. List write amplification, read amplification, and space amplification rather than choosing by slogan.
Source: DDIA, first edition, chapter 3, printed pp. 69-104.`
            },
            {
                title: "Lesson 6: Secondary, Compound, and Covering Indexes",
                content: `Learning Objective: select an index without overlooking update costs.
Core Theory: a secondary index adds an access path beyond the primary key. A compound index orders a tuple, so leading fields affect which ranges are contiguous. A covering index includes fields needed by a query and can avoid another lookup, at extra storage and maintenance cost. Full-text and spatial search have different indexing requirements from ordinary equality lookups.
Worked Example: (customer_id, created_at) groups each customer's orders by time. created_at alone is not the leading range. Adding every order's large notes to cover a small query may waste memory and increase writes.
Practice: specify one query, its selected fields, its filter, its ordering, and an index. Explain an alternative query that index does not directly serve.
Source: DDIA, first edition, chapter 3, printed pp. 69-104.`
            },
            {
                title: "Lesson 7: OLTP Is Not OLAP",
                content: `Learning Objective: separate transactional and analytical workloads.
Core Theory: online transaction processing (OLTP) usually performs short reads and updates to a few records. Online analytical processing (OLAP) aggregates many records to answer business questions. A warehouse derives data from operational systems so large scans do not compete directly with checkout traffic. Extraction and transformation create freshness, lineage, and reconciliation obligations.
Worked Example: checkout reads a product and writes an order; a monthly revenue report scans millions of order items. A star schema can represent sales facts with product and customer dimensions, but the meaning of historical dimension changes must be defined.
Practice: state how late refunds affect the revenue report and how you would reconcile it against operational order totals.
Source: DDIA, first edition, chapter 3, printed pp. 69-104.`
            },
            {
                title: "Lesson 8: Column Storage and Workload Evidence",
                content: `Learning Objective: justify analytical storage using scan shape.
Core Theory: column-oriented storage places values of the same field together, allowing a query to read relevant columns rather than entire rows. Repeated or ordered values can compress well; vectorized execution can process batches efficiently. This helps aggregation workloads but does not automatically optimize single-row transactional updates.
Worked Example: SUM(quantity * price_at_purchase) needs two measure columns and filter columns, not every customer's address and note. Row count, selectivity, compression, and materialization all affect cost.
Practice: design a benchmark with checkout traffic and a revenue scan running together. Report latency distributions, throughput, and write overhead. Explain why a single warm-cache microbenchmark cannot establish the best engine.
Source: DDIA, first edition, chapter 3, printed pp. 69-104.`
            }
        ]
    },
    {
        number: "System Design · Module 3",
        title: "Schema Evolution and Replication",
        description: "DDIA chapters 4-5: evolve data safely, trace replication lag, and compare single-leader, multi-leader, and leaderless systems.",
        duration: "60 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Backward and forward compatibility", "Writer and reader schemas", "REST and RPC", "Leader replication", "Failover", "Session guarantees", "Quorums", "Concurrent writes"],
        detailedDescription: "Follow data across versions and replicas, including what clients observe after a write and what can be lost during failover. Source: Designing Data-Intensive Applications, first edition (2017), chapters 4-5, printed pp. 111-140 and 151-193. Compatibility and replication guarantees must be stated for a specific protocol, not inferred from a product label.",
        learningGuide: {
            prerequisites: "Complete modules 1-2. Understand durable storage and a data schema. Replication copies data to more than one node; it does not split the dataset into shards.",
            setup: "Draw three replicas and a timeline on paper. Read DDIA chapters 4-5, printed pp. 111-140 and 151-193. Use logical log positions, not wall-clock guesses, to compare replication progress.",
            workedExample: {
                problem: "A note write at leader log position 42 is acknowledged. Replica A has applied through 41 and replica B through 42. The author immediately reads the note. Meanwhile old and new application versions coexist during a rollout.",
                steps: [
                    "A read from A can return the previous note even though the write succeeded. B is eligible for this session's read if the chosen protocol confirms it has applied position 42; the leader is another option while it is available.",
                    "Carry the minimum required position with the session or route the author's recent reads to the leader. Waiting for catch-up adds latency; rerouting or rejecting during failure must be part of the policy.",
                    "Make an added note field optional with defined defaults. A new reader must handle old stored records, and old readers must handle new messages if rollout requires that direction. Do not reuse a removed field tag in a tagged binary format."
                ],
                expected: "A read-your-writes policy based on applied progress plus a two-direction compatibility plan. Neither asynchronous copying nor a schema file alone proves those guarantees."
            },
            practice: {
                task: "Evaluate failover durability and quorum reasoning. Assume three fixed replicas and separately consider asynchronous leader acknowledgement versus leaderless w=2, r=2 operations.",
                cases: [
                    { input: "Leader acknowledges position 42 before followers persist it; leader is permanently lost", expected: "Promoting a follower can lose the acknowledged write. The durability promise must match the replication acknowledgement policy." },
                    { input: "n=3, w=2, r=2 with a stable replica set", expected: "Every read quorum overlaps every successful write quorum, but overlap alone does not guarantee linearizability under concurrency, failures, and version-selection rules." },
                    { input: "Two clients concurrently edit the same old note version using last-write-wins", expected: "One successful edit can be discarded; wall-clock timestamps do not establish causality or merge intent." }
                ],
                hint: "Ask what was persisted before the reply, which replicas participate, and how a read resolves versions.",
                solution: "For asynchronous failover, the acknowledged leader-only write may disappear; requiring another durable copy changes the cost and availability of acknowledgement but still requires a correct failover protocol. Quorum intersection is a set property, not a full consistency proof. Concurrent operations, incomplete writes, sloppy quorums, and conflict resolution can change observations. Preserve causally distinct edits for explicit merge when needed; use causal/version metadata rather than trusting wall clocks to identify concurrent changes."
            },
            interview: {
                question: "Can a rolling deployment be safe if only the new code understands new data?",
                answer: "Not when old instances or consumers still receive that data. Backward compatibility means new readers accept old data; forward compatibility means old readers accept new data. Test each required direction across database records, messages, and API boundaries, including defaults and unknown-field round trips."
            },
            readiness: ["Trace a stale read and select an eligible replica using an applied-log position.", "Explain one acknowledged-write loss scenario and one case where quorum overlap is insufficient."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Data Outlives Application Versions",
                content: `Learning Objective: reason about both directions of compatibility.
Core Theory: backward compatibility lets a new reader read old data. Forward compatibility lets an old reader read new data. Rolling releases, long-lived records, and delayed messages can require both. Compatibility includes field meaning, defaults, and value ranges, not just successfully parsing bytes.
Worked Example: an old client reads a new record, changes its title, and writes it back. If it drops an unknown visibility field, the round trip can change security-sensitive meaning even when both messages parse.
Practice: build a reader/writer matrix for versions 1 and 2. Add cases for missing fields, unknown fields, and a changed numeric range; say which deployment sequence is allowed.
Source: DDIA, first edition, chapter 4, printed pp. 111-140.`
            },
            {
                title: "Lesson 2: Encodings and Schema Resolution",
                content: `Learning Objective: compare encoding mechanisms without treating schema as magic.
Core Theory: JSON and XML trade human readability against size and type ambiguity. Tagged binary formats use stable field identifiers; reusing a deleted tag can misinterpret old data. Avro-style resolution uses writer and reader schemas to map fields and defaults. Language-specific serialization may couple data too tightly to one runtime and can be unsafe for untrusted inputs.
Worked Example: removing field 7 and later assigning 7 a different meaning lets stored messages decode into the wrong concept. Reserve old tags. In a schema-resolving format, ensure a new reader has a valid default for a field absent from old data.
Practice: propose an optional field addition, a safe rename strategy for your chosen format, and one incompatible semantic change.
Source: DDIA, first edition, chapter 4, printed pp. 111-140.`
            },
            {
                title: "Lesson 3: Dataflow Through Databases, Services, and Messages",
                content: `Learning Objective: identify who writes and reads each representation.
Core Theory: a database stores records that later code versions may read. A service request crosses independently deployed components. Asynchronous messages may be consumed much later. A remote procedure call is not a local function call: delay, retries, and an unknown outcome are possible. Message delivery does not imply that a business side effect has completed exactly once.
Worked Example: a create-note request times out after the server commits. A blind retry can create a second note. An application operation ID lets the server detect the repeated intent if the deduplication result is recorded atomically with the write.
Practice: sketch the writer/reader versions for a database, an API, and a queue. Define how each boundary handles an old payload.
Source: DDIA, first edition, chapter 4, printed pp. 111-140.`
            },
            {
                title: "Lesson 4: Single-Leader Replication",
                content: `Learning Objective: trace a write and bootstrap a follower.
Core Theory: a leader accepts writes and forwards changes to followers. Synchronous acknowledgement waits for specified replicas; asynchronous acknowledgement permits lag and may allow acknowledged writes to be lost after some failures. Bootstrapping requires a consistent snapshot paired with the exact log position from which to continue; an arbitrary copy plus later updates may omit or double-apply changes.
Diagram (Mermaid):
flowchart LR
A["Client write"] --> B["Leader"]
B --> C["Follower A"]
B --> D["Follower B"]
Worked Example: snapshot through position 40, then replay 41 onward. Starting at 43 misses two updates; blindly starting at 39 can repeat effects unless replay semantics handle overlap.
Practice: state the acknowledgement policy and recovery assumptions of a proposed note service.
Source: DDIA, first edition, chapter 5, printed pp. 151-193.`
            },
            {
                title: "Lesson 5: Failover and Split Brain",
                content: `Learning Objective: distinguish failover availability from data safety.
Core Theory: choosing a new leader requires failure detection, selecting a suitable replica, and redirecting clients. A timeout is evidence of suspicion, not proof of death. A former leader may still be alive and accepting writes, creating split brain. Reusing identifiers or losing acknowledged writes can also affect caches and external systems beyond the replicated database.
Worked Example: the leader persists an order and returns success, but a follower has not received it. Promoting that follower loses the order while the client still believes it exists. Automatic failover cannot manufacture missing data.
Practice: draw a partition with clients on both sides. Explain how leadership authority is enforced and what happens to writes that cannot obtain it.
Source: DDIA, first edition, chapter 5, printed pp. 151-193.`
            },
            {
                title: "Lesson 6: What Replication Lag Looks Like to Users",
                content: `Learning Objective: choose the session guarantee a workflow needs.
Core Theory: read-your-writes prevents an author seeing older state than their own write. Monotonic reads prevent a session moving backward after reading a newer version. Consistent-prefix reads prevent observing an effect without its earlier causal context. These guarantees are related but distinct, and session routing must survive changes of device or replica if that scope is required.
Worked Example: a user reads version 42 from B, then version 41 from A. Sticky routing may avoid this until B fails; a minimum applied-position requirement defines what a replacement must satisfy.
Practice: label which guarantee is broken when a reply appears before its original message and when a saved profile briefly disappears.
Source: DDIA, first edition, chapter 5, printed pp. 151-193.`
            },
            {
                title: "Lesson 7: Multi-Leader and Concurrent Edits",
                content: `Learning Objective: separate concurrency detection from conflict resolution.
Core Theory: multi-leader replication allows writes at several sites and can reduce dependence on a cross-site round trip. It also admits conflicting updates. Last-write-wins imposes a winner but may discard accepted intent, especially with clock skew. Causal/version metadata can distinguish a later edit from a concurrent one; it does not itself decide how the application should merge them.
Worked Example: two offline devices edit the same note version, one changing the title and one changing the body. A whole-document winner loses one edit; a field-level merge may work here but not for conflicting body changes.
Practice: define a conflict UI and merge policy for concurrent text edits. Do not claim timestamp order proves which user action depended on another.
Source: DDIA, first edition, chapter 5, printed pp. 151-193.`
            },
            {
                title: "Lesson 8: Leaderless Quorums and Repair",
                content: `Learning Objective: explain quorum overlap and its limits.
Core Theory: with n replicas, w write acknowledgements and r read responses can overlap when w+r>n under the relevant fixed-set assumptions. A read must still interpret versions correctly; concurrent and failed writes complicate guarantees. Sloppy quorums may use substitute nodes and do not necessarily provide the same intersection. Read repair fixes encountered divergence; anti-entropy examines background differences.
Worked Example: with n=3, w=2, r=2, a read intersects a completed write, but this alone is not a proof of linearizability. With r=1, the selected node may be stale. Hinted handoff helps restore copies after temporary outages, not eliminate conflict semantics.
Practice: compare latency, availability, and conflict handling for two quorum configurations. State the replica-set assumptions.
Source: DDIA, first edition, chapter 5, printed pp. 151-193.`
            }
        ]
    },
    {
        number: "System Design · Module 4",
        title: "Partitioning, Transactions, and Invariants",
        description: "DDIA chapters 6-7: route data, handle hot keys, and choose isolation that actually protects application rules.",
        duration: "60 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Range and hash partitions", "Hot keys", "Secondary indexes", "Rebalancing", "ACID", "MVCC", "Write skew", "Serializability"],
        detailedDescription: "Distribution and concurrency change the meaning of a seemingly simple read-modify-write. Learn partition placement and transactional isolation through explicit histories. Source: Designing Data-Intensive Applications, first edition (2017), chapters 6-7, printed pp. 199-218 and 221-267.",
        learningGuide: {
            prerequisites: "Complete modules 1-3. Know primary keys, secondary indexes, replication, and a transaction as a group of reads/writes. An invariant is a rule that valid application state must preserve.",
            setup: "Use a table of transaction steps on paper. Read DDIA chapters 6-7, printed pp. 199-218 and 221-267. Assume snapshot isolation unless a case explicitly says serializable; never infer an engine's isolation from the word ACID.",
            workedExample: {
                problem: "An on-call roster has Alice=true and Bob=true. The invariant requires at least one doctor on call. Two snapshot-isolated transactions each read both rows, then take their own doctor off call.",
                steps: [
                    "Both snapshots show two on-call doctors. Alice's transaction writes only Alice=false; Bob's writes only Bob=false. Their writes do not conflict on the same row.",
                    "Both may commit under snapshot isolation, leaving zero doctors. This is write skew: individually plausible decisions combine into an invalid state.",
                    "Use serializable execution with retry handling, or serialize the check and update by locking a shared guard row within each transaction under appropriate isolation. Merely locking each doctor's own row does not coordinate the predicate."
                ],
                expected: "A concurrent history that violates the invariant under snapshot isolation and a coordinated alternative that either rejects/retries one transaction or makes it observe only one remaining doctor."
            },
            practice: {
                task: "Protect the roster invariant and design a chat partition key. Compare per-doctor locking with shared coordination, then consider one room producing 40% of all message traffic.",
                cases: [
                    { input: "Each transaction locks only its own doctor row after reading the same two-doctor snapshot", expected: "Different row locks do not prevent the write-skew history; coordinate the shared invariant or use serializable isolation." },
                    { input: "Serializable transactions both attempt to leave the last two-doctor roster", expected: "Both cannot successfully commit that history; one must see the other's effect or abort, then retry and keep the last doctor on call." },
                    { input: "Partition by hash(room_id); one room accounts for 40% of writes", expected: "Hashing distributes different keys, not one hot key. Splitting that room changes ordering, routing, and merge requirements." }
                ],
                hint: "Look at what each transaction reads, not only the rows it writes. For sharding, identify the unit that must remain ordered.",
                solution: "Use a serializable transaction for roster changes and re-evaluate the predicate on retry. A shared guard-row approach requires acquiring the common lock before evaluating the rule, with an isolation/read policy that sees the proper state; own-row locks are insufficient. For chat, room_id gives locality and a simple ordering scope, but a single hot room may need substreams or a dedicated partition. Define how sequence assignment and read merging work before salting the key. Sharding increases capacity only when work can actually be distributed."
            },
            interview: {
                question: "Are ACID consistency and replication consistency the same property?",
                answer: "No. ACID consistency concerns application invariants and relies partly on application logic and constraints. Replication consistency describes observations across copies. Atomicity means all-or-nothing transaction effects, not automatically serializable execution. Specify the anomaly you need to prevent and the chosen mechanism."
            },
            readiness: ["Trace read skew, lost updates, and write skew as different histories.", "Explain partition-key locality, hot-key limits, and the write cost of a global secondary index."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Partitioning Splits, Replication Copies",
                content: `Learning Objective: select a partition key from the access pattern.
Core Theory: partitioning assigns subsets of data to different nodes; replication keeps copies of those subsets. Range partitioning preserves nearby keys for scans but can concentrate sequential inserts at one edge. Hash partitioning spreads different keys but loses easy range locality. Compound keys can hash one component while preserving ordering within another.
Worked Example: partitioning messages by room_id keeps a room's history together. Hashing each message ID spreads writes but makes room-history reads contact many partitions unless another access structure exists.
Practice: compare keys for customer order history and global chronological analytics. State which query gains locality and which becomes distributed.
Source: DDIA, first edition, chapter 6, printed pp. 199-218.`
            },
            {
                title: "Lesson 2: Skew and Hot Keys",
                content: `Learning Objective: recognize the workload hashing cannot balance.
Core Theory: a uniform hash spreads distinct keys, not accesses to a single popular key. A celebrity, giant tenant, or hot counter can overload one partition. Splitting a hot key with suffixes distributes writes at the cost of multi-part reads, aggregation, or a new ordering protocol. Detect skew using per-partition and per-key load, not only fleet-wide averages.
Worked Example: one room creates 40% of messages. Adding ten partitions does not divide that room's work when every message still maps by room_id. A dedicated partition isolates it but does not remove its single-stream limit.
Practice: propose substreams for a hot room and specify how a client retrieves ordered messages. Compare this with a commutative counter, where combining partial sums is simpler.
Source: DDIA, first edition, chapter 6, printed pp. 199-218.`
            },
            {
                title: "Lesson 3: Local and Global Secondary Indexes",
                content: `Learning Objective: account for distributed query and update costs.
Core Theory: a local secondary index describes only data in its own partition. A query lacking the primary partition key may need scatter/gather across partitions and can inherit the slowest response. A global index partitions index entries by the indexed term, providing a more direct lookup but requiring coordination or asynchronous updates across data and index placement.
Worked Example: orders partitioned by customer are easy to list per customer. Finding every order with status=delayed can contact all partitions with local indexes, or use a global status index whose freshness must be specified.
Practice: explain what a user sees when an asynchronous status index lags an order update. Choose whether stale or incomplete search results are allowed.
Source: DDIA, first edition, chapter 6, printed pp. 199-218.`
            },
            {
                title: "Lesson 4: Rebalancing and Request Routing",
                content: `Learning Objective: move data without treating membership as a constant.
Core Theory: hash(key) mod nodeCount remaps many keys when nodeCount changes, causing expensive movement. Fixed partitions assigned to nodes, dynamic range splits, or token-based placement provide different ways to rebalance. Routing can use a partition-aware client, a routing layer, or nodes that forward requests. Membership metadata must evolve consistently with migration and recovery.
Worked Example: allocate 1024 logical partitions to four nodes, then move selected partitions to a fifth. The key-to-partition mapping stays stable while partition-to-node ownership changes.
Practice: trace a request arriving during migration. Define the authority for ownership, how forwarding works, and how missing or duplicate effects are prevented. Do not assume copying files alone is safe migration.
Source: DDIA, first edition, chapter 6, printed pp. 199-218.`
            },
            {
                title: "Lesson 5: What a Transaction Promises",
                content: `Learning Objective: separate atomicity, isolation, durability, and invariants.
Core Theory: atomicity provides all-or-nothing transaction effects on abort. Isolation constrains interference from concurrent operations. Durability concerns persistence of a successful result under specified faults. ACID consistency describes preservation of application rules, which the database cannot infer in general. Multi-object writes need a transaction when partial completion would be invalid.
Worked Example: transferring 10 units requires a debit and credit together. Atomicity prevents only one becoming committed; weak isolation can still allow a separate lost-update bug. A successful commit whose reply is lost leaves the client uncertain, not automatically rolled back.
Practice: state the invariant and deduplication key for a transfer retry. Explain why blindly retrying an ambiguous commit can move money twice.
Source: DDIA, first edition, chapter 7, printed pp. 221-267.`
            },
            {
                title: "Lesson 6: Read Committed, Snapshots, and MVCC",
                content: `Learning Objective: distinguish committed data from a coherent snapshot.
Core Theory: read committed prevents dirty reads, but successive statements may see different committed states. Snapshot isolation presents a consistent versioned snapshot, commonly using multiversion concurrency control (MVCC). Version visibility and retention are part of the engine protocol. A snapshot is not equivalent to serial execution, and isolation-level names can differ between implementations.
Worked Example: a report reads account A before a committed transfer and account B after it, observing a misleading total. A coherent snapshot can prevent this read skew, yet still allow two decisions based on the same old predicate to violate a rule.
Practice: draw report and transfer steps in time. Identify which values belong to one valid snapshot and why write skew remains a separate concern.
Source: DDIA, first edition, chapter 7, printed pp. 221-267.`
            },
            {
                title: "Lesson 7: Lost Updates, Write Skew, and Phantoms",
                content: `Learning Objective: match each anomaly to the affected invariant.
Core Theory: a lost update occurs when read-modify-write overwrites another change. Atomic updates, compare-and-set, or appropriate locking can help. Write skew involves concurrent decisions that read shared state but write different records. A phantom changes the set of rows matching a predicate; locking only rows already found may miss a newly inserted match.
Worked Example: two transactions both see no booking for room R at time T, then insert different booking rows. Own-row locks do not protect absence. A suitable uniqueness constraint or serializable predicate handling can enforce the rule.
Practice: contrast a counter increment with on-call scheduling and nonoverlapping bookings. Name the invariant before selecting the concurrency mechanism.
Source: DDIA, first edition, chapter 7, printed pp. 221-267.`
            },
            {
                title: "Lesson 8: Three Paths to Serializability",
                content: `Learning Objective: compare serial execution, locking, and optimistic detection.
Core Theory: serializability makes concurrent committed transactions equivalent to some serial order. Serial execution avoids concurrency internally but needs short work and adequate partitioning. Two-phase locking coordinates conflicting access and can block or deadlock. Serializable snapshot isolation detects dangerous dependencies and aborts transactions rather than broadly blocking reads. Each has workload-dependent costs.
Worked Example: the two-doctor history cannot have both leave under a valid serial order. An abort is an expected concurrency outcome; retry the whole decision from fresh state with bounded attempts and explicit failure reporting.
Practice: compare contention and retry costs for a hot inventory item. Do not confuse two-phase locking with two-phase commit, which addresses a different problem.
Source: DDIA, first edition, chapter 7, printed pp. 221-267.`
            }
        ]
    }
];

courseData.systemDesignAdvanced = [
    {
        number: "System Design · Module 5",
        title: "Partial Failure, Consistency, and Consensus",
        description: "DDIA chapters 8-9: reason about timeouts, clocks, fencing, linearizability, ordering, and distributed agreement.",
        duration: "60 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Partial failure", "Timeouts", "Clock uncertainty", "Fencing tokens", "Linearizability", "CAP", "Causality", "Consensus and 2PC"],
        detailedDescription: "Use failure histories to distinguish what is known, suspected, or impossible to infer. Source: Designing Data-Intensive Applications, first edition (2017), chapters 8-9, printed pp. 273-312 and 321-375. The goal is precise guarantees, not a checklist of distributed-system acronyms.",
        learningGuide: {
            prerequisites: "Complete the four foundations modules. Understand replication, concurrent histories, transactions, and a network request that may fail without an immediate definitive answer.",
            setup: "Draw events in separate process lanes. Read DDIA chapters 8-9, printed pp. 273-312 and 321-375. Use logical tokens for authority and monotonic time for local durations; do not assume synchronized wall clocks.",
            workedExample: {
                problem: "Worker A holds lease token 7, then pauses. Its lease expires and worker B obtains token 8 and writes a file. A resumes and tries to overwrite the file using token 7.",
                steps: [
                    "A can be unaware that its lease expired. Checking its clock before the pause or relying on the lease service alone does not prevent the later write.",
                    "The protected storage must record the greatest accepted fencing token and reject requests with older tokens. Once token 8 has been accepted, token 7 cannot overwrite it.",
                    "Token issuance requires a suitable ordered authority. The token fences stale owners; it does not deduplicate repeated requests with token 8, authenticate callers, or make arbitrary external actions transactional."
                ],
                expected: "The storage accepts B's token 8 and rejects A's subsequent token 7. Safety depends on enforcement at the resource, not on a promise that processes will never pause."
            },
            practice: {
                task: "Analyze the fencing trace, an ambiguous timeout, and a network partition. State what can be guaranteed without guessing whether a remote node is dead.",
                cases: [
                    { input: "Storage has accepted token 8; paused owner sends token 7", expected: "Reject the stale write at storage. A lease without resource enforcement is insufficient." },
                    { input: "Client times out after sending a create request", expected: "The request may be lost, pending, or committed with a lost reply. Query by operation ID or use deduplicated retry; timeout is not proof of failure." },
                    { input: "Two separated sides must both answer reads/writes successfully using only local data", expected: "They cannot guarantee linearizability for a shared register through the partition; preserving that guarantee may require refusing or delaying some operations." }
                ],
                hint: "Separate safety from eventual progress. For each observation, list all remote histories still consistent with it.",
                solution: "Fence token 7 at the resource after token 8, and separately handle duplicate operations. An unknown request outcome needs an operation identifier tied to durable results; do not infer rollback from silence. During a partition, successful local operations on both sides cannot preserve real-time agreement on one shared value. Choose which operations may block or fail to preserve the required consistency. CAP is a trade-off under network faults, not an unrestricted instruction to pick any two letters."
            },
            interview: {
                question: "How do linearizability, serializability, and strict serializability differ?",
                answer: "Linearizability respects real-time ordering of operations on the relevant object. Serializability makes committed transactions equivalent to some serial execution, without necessarily respecting real time. Strict serializability combines serializable transactions with real-time ordering. Name the scope and property rather than saying strongly consistent."
            },
            readiness: ["Explain why a timeout cannot distinguish a dead node from delayed communication.", "Trace a stale-owner write and compare consensus with two-phase commit without confusing either with locking."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Partial Failure and Unknown Outcomes",
                content: `Learning Objective: distinguish evidence from certainty after a network fault.
Core Theory: components can fail independently. A request may be delayed or dropped, a server may pause or crash, and a reply may disappear after the work completed. A timeout cannot identify which occurred. Failure detectors trade speed against false suspicion; shorter deadlines can amplify overload through retries.
Worked Example: a client times out on create-order while the database commits. Retrying with a new order ID duplicates intent. Reusing an operation ID with a durable, atomic result lookup permits a safe retry within the defined retention scope.
Practice: enumerate three histories consistent with a timeout and propose an observable recovery action for each. Avoid success-shaped fallback responses when the outcome is unknown.
Source: DDIA, first edition, chapter 8, printed pp. 273-312.`
            },
            {
                title: "Lesson 2: Clocks, Pauses, and Leases",
                content: `Learning Objective: avoid using time as an unjustified source of authority.
Core Theory: wall clocks can drift or jump; they do not reliably order distributed events. A monotonic clock is appropriate for local elapsed durations but is not a global timestamp. Garbage collection, scheduling, and other pauses can suspend a process longer than a lease. A process may resume with stale assumptions even if it checked its lease earlier.
Worked Example: A checks its lease, pauses for 30 seconds, and resumes after B has become owner. A's old check cannot authorize its new storage write.
Practice: distinguish an elapsed-request timer, a user-facing timestamp, and a leadership token. Explain which can tolerate approximate time and which requires a protocol.
Source: DDIA, first edition, chapter 8, printed pp. 273-312.`
            },
            {
                title: "Lesson 3: Fencing and System Models",
                content: `Learning Objective: state the assumptions behind a safety claim.
Core Theory: fencing tokens increase with successive ownership grants; the protected resource rejects tokens older than authority it has already accepted. Leases alone are insufficient. Safety says a forbidden outcome never occurs; liveness says useful progress eventually occurs under stated assumptions. Crash-stop, crash-recovery, and Byzantine models allow different kinds of failure. An algorithm's guarantee depends on the model.
Diagram (Mermaid):
flowchart LR
A["Paused owner token 7"] --> C["Storage: highest token 8"]
B["Current owner token 8"] --> C
C --> D["Reject token 7"]
Worked Example: storing the token only in the lease service leaves the file store unprotected. Enforce it at the write boundary.
Practice: state what must persist across a storage restart to keep rejecting stale owners.
Source: DDIA, first edition, chapter 8, printed pp. 273-312.`
            },
            {
                title: "Lesson 4: Linearizability Versus Serializability",
                content: `Learning Objective: identify real-time and transactional ordering constraints.
Core Theory: a linearizable operation behaves as if it takes effect at one instant between invocation and response. If a write finishes before a later read starts, the read cannot ignore that completed write in the relevant history. Serializability instead concerns transactions being equivalent to some serial order. Strict serializability combines the two. These distinctions matter for locks, uniqueness, and cross-system checks.
Worked Example: a leader accepts a new value, replies, and a later read from a lagging replica returns the old value. That history violates linearizability, even if each individual database transaction used serializable isolation.
Practice: draw a nonoverlapping write then read, followed by overlapping operations. Identify what the real-time constraint requires in each.
Source: DDIA, first edition, chapter 9, printed pp. 321-375.`
            },
            {
                title: "Lesson 5: CAP Under a Network Partition",
                content: `Learning Objective: describe the actual partition-time trade-off.
Core Theory: CAP's availability notion requires operations at nonfailed nodes to complete; it is not an uptime percentage or a latency percentile. If separated replicas both successfully serve shared-state operations without communication, some histories cannot remain linearizable. Preserving that property can require rejecting or delaying operations on one side. Normal operation and other consistency models have additional trade-offs.
Worked Example: A completes x=1 while isolated B later serves x=0 without learning the write. Both sides answered, but real-time recency was broken. Blocking B's read preserves that constraint at the cost of partition-time availability.
Practice: choose a policy separately for inventory reservation and an approximate recommendation count. Explain the business consequence, not just a CAP label.
Source: DDIA, first edition, chapter 9, printed pp. 321-375.`
            },
            {
                title: "Lesson 6: Causality and Total Order",
                content: `Learning Objective: distinguish dependencies from an imposed ordering.
Core Theory: causality forms a partial order: some events depend on others, while concurrent events have no such dependency. Lamport timestamps provide an order compatible with causality, with a tie-breaker for a total order, but do not detect concurrency. A lower Lamport timestamp alone does not prove a causal relationship. Assigning sortable numbers also does not establish when all participants can safely finalize a decision.
Worked Example: a reply depends on an earlier message, but simultaneous messages from disconnected clients may be concurrent. Sorting timestamps can provide display order without proving which message was known to either author.
Practice: mark dependent and concurrent pairs in a three-client chat timeline. Explain what extra information is needed to preserve causal delivery.
Source: DDIA, first edition, chapter 9, printed pp. 321-375.`
            },
            {
                title: "Lesson 7: Atomic Commit Is Not Locking",
                content: `Learning Objective: explain why two-phase commit can block.
Core Theory: two-phase commit (2PC) coordinates an all-or-nothing decision among participants: prepare, then commit or abort. A prepared participant may need the coordinator's durable decision before it can proceed. Coordinator failure can leave it blocked. Two-phase locking (2PL) controls concurrent access for isolation; it is not the same protocol despite the similar name.
Worked Example: two databases prepare a transfer, then the coordinator becomes unavailable before participants learn its decision. A participant cannot safely invent a local abort if another may already have committed.
Practice: compare local transaction atomicity, distributed atomic commit, and a compensating workflow. A compensation is a new business action, not proof the original action never happened.
Source: DDIA, first edition, chapter 9, printed pp. 321-375.`
            },
            {
                title: "Lesson 8: Consensus and Ordered Logs",
                content: `Learning Objective: state what agreement protocols guarantee.
Core Theory: consensus requires participants to agree on a decision, not decide conflicting values, choose an allowed proposed value, and eventually terminate under the protocol's progress assumptions. Leader terms or epochs and overlapping quorums prevent competing committed histories when used correctly. Total-order broadcast delivers the same sequence to participants and is closely connected to repeated agreement. A minority partition commonly cannot make progress in majority-based protocols.
Worked Example: three voters require two for a quorum; one isolated voter cannot elect and commit independently. A paused old leader must not overwrite a newer committed history.
Practice: explain why a majority protocol can preserve safety during a partition while losing progress on the minority side. Do not claim arbitrary delays permit guaranteed termination.
Source: DDIA, first edition, chapter 9, printed pp. 321-375.`
            }
        ]
    },
    {
        number: "System Design · Module 6",
        title: "Batch Processing and Derived Data",
        description: "DDIA chapter 10: build repeatable computations over bounded input, choose joins, and recover from failed workers.",
        duration: "45 min",
        lessons: "6 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Bounded input", "Unix composability", "MapReduce", "Shuffle", "Join strategies", "Skew", "Dataflow engines", "Deterministic retry"],
        detailedDescription: "Treat batch outputs as derived datasets that can be rebuilt from defined inputs. Compare execution and join strategies without requiring a cloud cluster. Source: Designing Data-Intensive Applications, first edition (2017), chapter 10, printed pp. 389-431.",
        learningGuide: {
            prerequisites: "Complete the foundations and module 5. Know grouping, a join, and the difference between source records and a derived report.",
            setup: "Use the small event table below on paper or in a local script. Read DDIA chapter 10, printed pp. 389-431. Pin input and dimension versions; the exercise has no external writes.",
            workedExample: {
                problem: "Compute paid revenue per customer from immutable events: e1=(A,paid,10), e2=(A,refunded,10), e3=(B,paid,7), e4=(A,paid,5). For this exercise sum only paid events; refunds are excluded, not subtracted.",
                steps: [
                    "Filter status=paid to keep e1, e3, and e4. Emit (A,10), (B,7), (A,5). The metric definition matters: this is gross paid-event revenue, not net revenue.",
                    "Shuffle/group by customer so the two A values meet at the same reducer. Sum A=15 and B=7; ensure every accepted input occurrence contributes once in the committed output.",
                    "A worker failure may rerun a task. Write attempt output to a temporary location and publish only accepted task results, then publish a complete job version; do not append a second copy to a live report."
                ],
                expected: "A=15, B=7 and a reproducible input-to-output lineage. Retrying an attempt must not double the committed report; publication and source duplicate semantics are separate concerns."
            },
            practice: {
                task: "Evaluate the report with an empty input, a failed attempt, and a small customer dimension. Pick a join strategy and a publication rule.",
                cases: [
                    { input: "No paid events in the bounded input", expected: "An empty grouped result, not fabricated zero-valued customers unless the report contract explicitly requests a dimension outer join." },
                    { input: "Reducer writes A=15, crashes before acceptance, and reruns", expected: "Publish one accepted attempt's A=15; never append both attempts and report A=30." },
                    { input: "Customer dimension fits in every worker's memory; events are much larger", expected: "A broadcast hash join can avoid shuffling the large event stream for the join, provided dimension version and duplicate-key semantics are pinned." }
                ],
                hint: "A task's attempted output is not the same as committed job output. Joining a dimension changes meaning if its contents drift between retries.",
                solution: "The filter and grouping produce no rows for empty input. Task attempts need isolated outputs and a commit/publish protocol so only one attempt contributes. Pin the event snapshot and customer-dimension version. Broadcast a small dimension when memory permits; define what to do with unknown customers and duplicate dimension keys. If the dimension is too large, partition both sides by join key or use a sort-merge strategy. A deterministic computation also avoids current time, unseeded randomness, and unversioned remote lookups during retry."
            },
            interview: {
                question: "Why is rebuilding an index with a batch job safer than incrementally patching unknown state?",
                answer: "A versioned input snapshot and deterministic transformation produce an independently checkable replacement. Publish it only after validation, then switch readers. This separates failed attempts from the live dataset and allows rollback, but requires input retention, output validation, and a safe publication boundary."
            },
            readiness: ["Trace map, shuffle, and reduce on concrete records and define duplicate input handling.", "Choose a join using input size, memory, skew, and output semantics rather than a framework name."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Bounded Inputs and Reproducible Outputs",
                content: `Learning Objective: define the boundary of a batch computation.
Core Theory: batch processing operates on a finite input dataset and produces derived output. Immutable inputs make retries and independent comparison easier. Reproducibility requires pinning code, configuration, and reference data as well as input files. An output that changes because a dimension lookup uses today's state is not a reproducible historical calculation.
Worked Example: recomputing yesterday's sales with a changed product-category mapping changes category totals even if orders are unchanged. Version the dimension or explicitly define the report as using current categories.
Practice: list the input snapshot, transformation version, metric definition, and validation checks for a daily report. Explain whether duplicate source events are legitimate occurrences or should be deduplicated.
Source: DDIA, first edition, chapter 10, printed pp. 389-431.`
            },
            {
                title: "Lesson 2: Composable Data Transformations",
                content: `Learning Objective: separate transformations so their contracts can be inspected.
Core Theory: Unix-style pipelines illustrate small tools connected through consistent interfaces. Filter, extract, sort, group, and aggregate stages can each be tested with small inputs. Sorting enables adjacent equal keys to be grouped with bounded working memory compared with holding every key at once. Distributed execution adds placement and fault-recovery costs to the same logical operations.
Worked Example: extract customer IDs from paid events, sort the IDs, then count adjacent runs. The output answers event counts, not money totals; changing the metric requires changing the emitted values.
Practice: trace filter-to-group revenue on the module's four records. Specify input encoding and malformed-record handling instead of silently dropping bad rows.
Source: DDIA, first edition, chapter 10, printed pp. 389-431.`
            },
            {
                title: "Lesson 3: MapReduce and Shuffle",
                content: `Learning Objective: explain why grouping requires data movement.
Core Theory: map transforms input records into keyed intermediate records. Shuffle partitions and orders those records so each reducer receives its key groups. Reduce combines the group into output. Network traffic, sorting, spilling, and the largest group can dominate runtime even when the user function is simple.
Diagram (Mermaid):
flowchart LR
A["Immutable paid events"] --> B["Map customer and amount"]
B --> C["Shuffle by customer"]
C --> D["Reduce sums"]
D --> E["Versioned report"]
Worked Example: A's values 10 and 5 must meet to produce 15. Partial sums can reduce transfer for associative aggregation, but are not valid for every computation.
Practice: explain why averaging local averages without counts gives the wrong result for unequal partition sizes.
Source: DDIA, first edition, chapter 10, printed pp. 389-431.`
            },
            {
                title: "Lesson 4: Join Strategies and Cardinality",
                content: `Learning Objective: pick a join from size and placement constraints.
Core Theory: a sort-merge join brings equal keys together in sorted order. A broadcast hash join copies a sufficiently small side to workers. A partitioned hash join routes both sides by join key. Missing keys and duplicate keys affect semantics: two matching rows on each side produce four combinations in an ordinary join.
Worked Example: a small customer dimension can be broadcast to annotate large sales input. If customer_id appears twice in the dimension, revenue may double when joined unless the data contract forbids or resolves that duplication.
Practice: specify inner versus outer join behavior, uniqueness rules, memory limits, and the dimension version. Explain when broadcast stops being feasible.
Source: DDIA, first edition, chapter 10, printed pp. 389-431.`
            },
            {
                title: "Lesson 5: Skew and Dataflow Engines",
                content: `Learning Objective: explain why equal worker counts do not mean equal work.
Core Theory: a hot grouping key can send most input to one worker. Associative partial aggregation can reduce that volume, while joins and order-sensitive operations may need different skew handling. Dataflow engines express richer graphs and can avoid unnecessary intermediate disk materialization, but memory pressure and recovery still matter. More parallel tasks cannot divide a logically indivisible step without changing its algorithm.
Worked Example: one merchant has 80% of sales. A sum can be partially aggregated across subkeys and then combined; a full ordered transaction history cannot be replaced by one sum.
Practice: choose a skew strategy for counting versus joining a giant customer group. State which operations are associative and what information partial results must retain.
Source: DDIA, first edition, chapter 10, printed pp. 389-431.`
            },
            {
                title: "Lesson 6: Retry, Commit, and Publish",
                content: `Learning Objective: prevent repeated attempts from corrupting final output.
Core Theory: a failed task may be rerun, so attempted output must not be confused with committed output. Deterministic transformations let replacement attempts reproduce the same result. External side effects, such as sending email from a map function, are not protected merely because files are committed once. A derived dataset can be validated and published as a new version rather than mutating live results piecemeal.
Worked Example: two attempts each compute A=15. Accepting one attempt yields 15; appending both to a shared table yields 30. Use a supported task-output commit mechanism and a separate job publication boundary.
Practice: define validation, rollback, and retention for replacing a search index generated by a batch job.
Source: DDIA, first edition, chapter 10, printed pp. 389-431.`
            }
        ]
    },
    {
        number: "System Design · Module 7",
        title: "Streams, Change Capture, and Event-Time State",
        description: "DDIA chapter 11: use logs, CDC, replay, windows, and idempotent processing without overclaiming exactly-once effects.",
        duration: "45 min",
        lessons: "6 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Partitioned logs", "Offsets and replay", "CDC", "Event sourcing", "CQRS", "Event time", "Late events", "Idempotence"],
        detailedDescription: "Move from bounded computations to ongoing events while keeping ordering, retention, state, and side effects explicit. Source: Designing Data-Intensive Applications, first edition (2017), chapter 11, printed pp. 439-481.",
        learningGuide: {
            prerequisites: "Complete module 6 and understand replication logs, task retries, and derived datasets. Event time is when an event occurred; processing time is when a processor handles it.",
            setup: "Use a paper log with offsets and a state table. Read DDIA chapter 11, printed pp. 439-481. Window cases use UTC and half-open intervals [start,end); assume unique event IDs and state an explicit lateness policy.",
            workedExample: {
                problem: "Maintain view counts for [10:00,10:01) from unique events: v1 at 10:00:20, v2 at 10:00:50, and v3 at 10:00:40 arriving at 10:02:00. The exercise allows corrections until 10:03:00 processing time.",
                steps: [
                    "Place all three events in the 10:00 event-time window, irrespective of arrival time. The provisional count after v1 and v2 is 2.",
                    "v3 arrives before the stated correction deadline, so update the count to 3 and emit a versioned correction. The deadline is an exercise policy, not a universal watermark guarantee.",
                    "If v2 is replayed after a restart, suppress the repeated event ID using state that is recovered consistently with the input position and count. Do not increment to 4."
                ],
                expected: "Provisional count 2, corrected count 3, and unchanged count 3 after duplicate v2. An event exactly at 10:01:00 belongs to the next half-open window."
            },
            practice: {
                task: "Trace window boundaries, replay, and a notification side effect. Explain which state and external systems participate in the claimed processing guarantee.",
                cases: [
                    { input: "Unique event at exactly 10:01:00", expected: "Assign to [10:01,10:02), not [10:00,10:01)." },
                    { input: "v2 redelivered after its count and deduplication record were atomically committed", expected: "Do not increment the count again; recover count, event-ID state, and offset consistently." },
                    { input: "Email sent; worker crashes before checkpoint", expected: "Replay can send another email unless the external delivery path has its own deduplication/transactional protocol; checkpointing alone is insufficient." }
                ],
                hint: "A processing guarantee has a boundary. Ask whether the count, offset, deduplication record, and recipient service lie inside that boundary.",
                solution: "Use half-open event-time windows and publish revisions for accepted late events. Recover state and positions together using the engine's supported protocol; define how long deduplication IDs are retained relative to replay. For external notifications, an outbox can durably record delivery intent with business state, but its dispatcher may still retry. A cooperating recipient or gateway needs an idempotency key if repeated send attempts must not create repeated effects. Do not label an uncoordinated email call exactly once."
            },
            interview: {
                question: "How are change data capture and event sourcing different?",
                answer: "CDC exposes changes to stored records, often to keep derived views aligned. Event sourcing stores domain events as the authoritative history of accepted actions. A command such as reserve-seat must be validated before becoming a fact such as seat-reserved. Replaying facts should not repeat irreversible external actions."
            },
            readiness: ["Trace a CDC bootstrap from a consistent snapshot and its corresponding log position.", "Define event-time boundaries, late-data corrections, replay retention, and the scope of any exactly-once claim."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Brokers, Partitioned Logs, and Replay",
                content: `Learning Objective: identify ordering and retention boundaries.
Core Theory: a partitioned log retains an ordered sequence per partition and consumers track offsets. Independent consumers can maintain different views and replay retained data. Queue-like brokers often emphasize distributing and acknowledging work, while logs emphasize retained history; actual systems require protocol-specific analysis. Per-partition order does not imply global order, and retention bounds how far recovery can rewind.
Worked Example: messages keyed by room share one log partition for an ordering scope. A consumer that falls behind beyond retention cannot rebuild solely from its old offset; it needs another retained source or snapshot.
Practice: choose partition keys for chat and analytics separately. Define what happens if the oldest required offset has already been deleted.
Source: DDIA, first edition, chapter 11, printed pp. 439-481.`
            },
            {
                title: "Lesson 2: Dual Writes and Change Data Capture",
                content: `Learning Objective: maintain derived views from one authoritative change sequence.
Core Theory: writing a database and search index independently can diverge after one write fails. Concurrent requests can also arrive in different orders at the two systems even without failures. CDC exposes database changes so derived views follow committed source changes. Bootstrap requires a consistent snapshot paired with the corresponding change-log position, followed by ordered catch-up.
Worked Example: database title ends at B but the index receives B then delayed A, ending at A. Source-sequenced updates or version checks avoid applying the stale change as current.
Practice: draw snapshot through position 100 and replay from 101. Explain how an index rebuild handles deletes, repeated changes, and a gap in retained history.
Source: DDIA, first edition, chapter 11, printed pp. 439-481.`
            },
            {
                title: "Lesson 3: Event Sourcing, Commands, and CQRS",
                content: `Learning Objective: distinguish accepted facts from requested actions.
Core Theory: event sourcing keeps domain events as a source of truth from which state is derived. A command can be rejected; a committed event records an accepted fact. CQRS separates command handling from read-optimized views and can be used without requiring every application to use event sourcing. The read model may lag, and event schemas still evolve over time.
Worked Example: reserve-seat is a request. Seat-reserved is emitted only after validating capacity under an appropriate concurrency protocol. Replaying the accepted event updates a view; it must not attempt a new reservation.
Practice: define rejected-command handling, event versioning, and the user's read-after-write behavior for a booking flow.
Source: DDIA, first edition, chapter 11, printed pp. 439-481.`
            },
            {
                title: "Lesson 4: Event Time, Windows, and Late Data",
                content: `Learning Objective: define time semantics before aggregating events.
Core Theory: processing time reflects arrival and execution; event time reflects when an event occurred according to its source. Delays and skew can separate them. Tumbling, hopping, and session windows group events differently. Watermarks express a processor's estimate or policy about event-time progress, not proof that a later event can never arrive. Define corrections and treatment beyond the lateness horizon.
Worked Example: an event from 10:00:40 arrives at 10:02:00. In an event-time [10:00,10:01) count, it revises that earlier window if the policy permits, rather than being counted as a 10:02 event.
Practice: state UTC, boundary inclusion, deduplication, and a late-event reconciliation path for daily active-user counts.
Source: DDIA, first edition, chapter 11, printed pp. 439-481.`
            },
            {
                title: "Lesson 5: Stream Joins and Materialized State",
                content: `Learning Objective: define which version of related data a join uses.
Core Theory: stream-table joins enrich an event from table state; stream-stream joins correlate events within a defined temporal relationship. State retention must cover allowed arrival delays and join windows. Using current table values versus values as of event time answers different questions. Derived views move work onto the write path and accelerate reads at the cost of update work, storage, and lag.
Worked Example: enriching yesterday's purchase with today's customer region may move revenue between regions. A historical report needs an explicit as-of policy or a purchase-time snapshot.
Practice: join ad impressions to clicks arriving up to one hour later. State unmatched-click handling, state cleanup, and how corrections affect already published metrics.
Source: DDIA, first edition, chapter 11, printed pp. 439-481.`
            },
            {
                title: "Lesson 6: Fault Recovery and Exactly-Once Boundaries",
                content: `Learning Objective: explain duplicate suppression across the actual effect boundary.
Core Theory: replay after failure can repeat processing. Checkpoints can recover input positions with internal state, but an external HTTP call may already have succeeded before a crash. Idempotent writes, durable deduplication, and transactional coordination protect different boundaries. Deterministic replay needs stable inputs and configuration; expired event-ID state can make an old replay look new.
Diagram (Mermaid):
flowchart LR
A["Retained log"] --> B["Processor state and position"]
B --> C["Transactional or idempotent sink"]
B --> D["External effect needs separate protocol"]
Worked Example: sending email then checkpointing permits a repeated send after failure. An outbox records intent durably but does not alone deduplicate delivery.
Practice: mark the exact participating systems in an exactly-once claim and give a crash point outside that guarantee.
Source: DDIA, first edition, chapter 11, printed pp. 439-481.`
            }
        ]
    },
    {
        number: "System Design · Module 8",
        title: "Integrated Systems and End-to-End Correctness",
        description: "DDIA chapter 12: combine authoritative records, derived views, replay, reconciliation, and privacy in original design capstones.",
        duration: "45 min",
        lessons: "6 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Systems of record", "Derived views", "Read/write trade-offs", "Operation IDs", "Timeliness and integrity", "Reconciliation", "Privacy", "Design capstones"],
        detailedDescription: "Apply the book's principles to original chat, feed, short-link, and analytics exercises. These are teaching scenarios, not architectures copied from the book or verified production blueprints. Source: Designing Data-Intensive Applications, first edition (2017), chapter 12, printed pp. 489-544, with earlier chapters referenced for supporting mechanisms.",
        learningGuide: {
            prerequisites: "Complete modules 1-7. Be able to specify an invariant, ordering scope, consistency guarantee, and replay policy without relying on a product name.",
            setup: "Use a text editor or paper to create an architecture and event timeline. Read DDIA chapter 12, printed pp. 489-544. Use the assumed workload below and treat correctness claims as hypotheses to test.",
            workedExample: {
                problem: "Design chat with 10000 active rooms averaging 1 accepted message/s each, 1000 bytes/message, and ordered history per room. A search view may lag by 5 seconds; acknowledged messages must remain recoverable under the stated replication-failure model.",
                steps: [
                    "The aggregate is 10000 messages/s and 10 MB/s raw, about 864 GB/day if sustained for 86400 seconds. This is an exercise load excluding replicas, indexes, attachments, and skew. Ask for retention and maximum room rate before sizing storage.",
                    "Choose one authoritative per-room acceptance path with stable operation IDs and an ordering protocol. Atomically record message intent/result and delivery intent using the storage protocol; do not independently dual-write an uncoordinated search index.",
                    "Feed search and analytics from committed changes. A 5-second lag objective requires monitoring and a defined degraded state, not a promise that asynchronous processing always meets it. Read-after-write for the sender uses the authoritative path or an applied-position gate.",
                    "Rebuild derived views from retained history or snapshots with matching offsets. Enforce authorization and deletion policies in source and derived views; define how old backups and replay interact with privacy requirements."
                ],
                expected: "An architecture with explicit authority, per-room ordering, acknowledgement durability, replay, and lag policies, plus raw-load estimates. Partitioning by room preserves locality but does not solve a single hot room."
            },
            practice: {
                task: "Test the chat design with a repeated send, a delayed search update, and a rebuild after deletion. Specify expected behavior rather than just naming infrastructure.",
                cases: [
                    { input: "Same authorized sender retries operation ID op-9 with the same payload after a lost reply", expected: "Return the recorded result without accepting another message, within the documented deduplication retention scope; reject conflicting reuse of the ID." },
                    { input: "Search consumer lags 30 seconds against a 5-second freshness objective", expected: "Report a violated freshness objective and expose degraded/stale state; authoritative history must remain correct rather than silently treating incomplete search as complete." },
                    { input: "A deleted message exists in an older retained snapshot used for rebuild", expected: "Apply the appropriate deletion policy and subsequent deletion records before publication; do not resurrect the message or leak it through derived views." }
                ],
                hint: "Separate user intent, authoritative commit, propagation, and publication. Follow the operation ID and deletion policy across every boundary.",
                solution: "Scope op-9 to the caller and operation type, validate payload identity, and commit deduplication/result state with acceptance. Protect against retries beyond the chosen retention window through a documented policy. Monitor source-to-view progress and alert on the lag breach; use authoritative history for required fresh reads or explicitly fail/degrade search. A rebuild must include deletion state and enforce access controls before swapping readers to the new view. Reconciliation compares source and derived counts/versions to detect gaps. A successful backup restore is tested for correctness and privacy, not only file readability."
            },
            interview: {
                question: "Does asynchronous propagation necessarily weaken data integrity?",
                answer: "No. Timeliness and integrity are separate: a correctly derived view can lag while preserving valid relationships, whereas a fast dual write can diverge. Define allowed staleness, durable ordering, retry semantics, and reconciliation. Strict cross-record constraints may still require coordination at the authoritative acceptance boundary."
            },
            readiness: ["Present a design with requirements, estimates, invariants, alternatives, failure histories, and explicit unresolved risks.", "Demonstrate duplicate suppression, derived-view repair, and a deletion-aware rebuild without claiming untested production readiness."]
        },
        detailedContent: [
            {
                title: "Lesson 1: Systems of Record and Derived Views",
                content: `Learning Objective: identify where a fact becomes authoritative.
Core Theory: a system of record holds accepted source facts; a derived dataset can be reconstructed from them. Indexes, caches, warehouses, and read models have different access strengths. Integrating them requires a reliable change path, not an assumption that all copies update atomically. Ordered changes and version checks help keep derived state aligned.
Diagram (Mermaid):
flowchart LR
A["Validated operation"] --> B["Authoritative commit"]
B --> C["Committed change sequence"]
C --> D["Search view"]
C --> E["Analytics view"]
C --> F["Notification intent"]
Worked Example: chat history is authoritative while search is derived. A missing search result is not proof the message was never accepted.
Practice: assign an owner, rebuild source, and freshness policy to every box in your design.
Source: DDIA, first edition, chapter 12, printed pp. 489-544.`
            },
            {
                title: "Lesson 2: Read Paths, Write Paths, and Reprocessing",
                content: `Learning Objective: compare precomputed views with computation at read time.
Core Theory: materializing a view moves work to updates and speeds queries, but increases update fan-out and maintenance. Computing on read defers that work but can increase latency and repeated computation. Retained source history lets a new view run alongside an old one, compare results, and switch readers after validation. Reversibility depends on retaining enough source information.
Worked Example: an original feed exercise compares pushing each post into follower inboxes with merging followed authors at read time. A very popular author makes write fan-out expensive; a hybrid design needs an explicit merge, duplicate, and ordering policy.
Practice: state a follower-count distribution and compare costs for ordinary versus celebrity authors. Define rebuild and rollback for a changed ranking view.
Source: DDIA, first edition, chapter 12, printed pp. 489-544; chapter 1, printed pp. 3-23, for workload fan-out.`
            },
            {
                title: "Lesson 3: End-to-End Operation Identity",
                content: `Learning Objective: protect intent across retries and system boundaries.
Core Theory: transport-level delivery claims do not automatically prevent repeated business operations. Carry a stable operation identifier from the client through acceptance and downstream processing. Deduplication needs an atomic relationship with the protected effect, a caller/operation scope, a payload-reuse policy, and retention aligned with possible retries. Irreversible effects require cooperation at their own boundary.
Worked Example: an original short-link exercise reserves a unique alias and stores its target in one coordinated transaction. A repeated create request returns the same result; two different targets using the same operation ID are rejected. A uniqueness rule needs actual coordination or constraint enforcement, not timestamp luck.
Practice: define retry behavior after commit-with-lost-reply and after deduplication records expire.
Source: DDIA, first edition, chapter 12, printed pp. 489-544; chapters 7 and 9 for constraints and coordination.`
            },
            {
                title: "Lesson 4: Timeliness, Integrity, and Compensation",
                content: `Learning Objective: separate delayed visibility from invalid state.
Core Theory: timeliness describes when data becomes visible; integrity describes whether valid facts and constraints are preserved. Asynchronous derived views can be correct yet stale. Strict uniqueness or nonnegative inventory needs an appropriate acceptance protocol, even when downstream displays lag. Compensation is a later business action and may not reverse every consequence.
Worked Example: a booking view may show an old seat count, but accepted reservations must not exceed capacity. Two isolated sellers accepting the last seat without coordination can oversell; later cancellation is a policy with user consequences, not a proof the invariant held.
Practice: separate the reservation invariant, display freshness objective, and compensation policy. Explain the partition-time choice for each.
Source: DDIA, first edition, chapter 12, printed pp. 489-544.`
            },
            {
                title: "Lesson 5: Audit, Reconciliation, and Privacy",
                content: `Learning Objective: make data correctness and deletion verifiable.
Core Theory: end-to-end checks find corruption that individual components may miss. Reconciliation compares source facts with derived results; audits require understandable lineage and access control. Backups need restore drills and validation. Retained immutable data improves replay but creates privacy and deletion tensions; define collection purpose, access, retention, and how deletion affects views, archives, and rebuilt datasets.
Worked Example: a chat message deleted from the live store can reappear when an old snapshot builds search. Apply deletion state and access rules before publishing the rebuild. Logs are not exempt from privacy obligations merely because they aid debugging.
Practice: propose discrepancy detection, repair, and a deletion-aware restore check. Do not put real personal data into learning fixtures.
Source: DDIA, first edition, chapter 12, printed pp. 489-544.`
            },
            {
                title: "Lesson 6: Capstone Design Review",
                content: `Learning Objective: defend an integrated design with concrete histories.
Core Theory: a credible design ties requirements to mechanisms and tests. An architecture diagram alone does not establish durability, ordering, consistency, or correctness. Document workload assumptions, authority, failure domains, degraded behavior, and operational recovery. Include alternatives and explain what new evidence would change the decision.
Worked Example: review the module's original chat architecture using three histories: accepted send with lost response, paused old owner after failover, and deletion during index rebuild. For analytics, add a late event and a replayed event; for feed, add a hot author.
Practice: produce a requirements sheet, load estimate, original diagram, two alternative designs, and expected outcomes for five failure cases. Have another learner challenge one claimed guarantee.
Recap:
- Use the book to reason about mechanisms.
- Distinguish assumptions from measured evidence.
- Preserve correctness beyond component boundaries.
Source: DDIA, first edition, chapter 12, printed pp. 489-544, integrating chapters 1-11.`
            }
        ]
    }
];

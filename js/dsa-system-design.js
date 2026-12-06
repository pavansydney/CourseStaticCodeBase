// ============================================================
// DSA curriculum for broad audiences:
// college grads, non-IT learners, and working engineers.
// Loaded on Courses page after script.js.
// ============================================================

/* global courseData */

courseData.dsaFoundations = [
    {
        number: "DSA · Module 1",
        title: "Problem Solving Mindset, Big-O, and Correctness",
        description: "Build a repeatable approach for solving problems and explaining complexity with confidence.",
        duration: "90 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Problem parsing", "Constraints to complexity", "Brute force baseline", "Invariants", "Dry runs", "Edge cases", "Optimization playbook", "Complexity communication"],
        detailedDescription: "This module turns problem solving into a disciplined workflow used by strong candidates in interviews and real engineering tasks.",
        learningGuide: {
            prerequisites: "Know variables, integer addition, array indexing from zero, if statements, and for loops. A pair means two different positions; equal values at different positions are allowed.",
            setup: "Use Node.js 18+ or a browser console for this guide's JavaScript; the lessons also show Python. Paste each function, call it with the sample inputs, and write down the return value before running.",
            workedExample: {
                problem: "Pair-sum existence: given an unsorted integer array of length 0..100000, values and target in -1000000..1000000, return whether two distinct indices sum to target. Input [2,7,11,15], target 9; output true.",
                steps: [
                    "Baseline: for each i, scan j from i+1 to n-1. For i=0,j=1, 2+7=9, so return true. This visits at most n(n-1)/2 pairs.",
                    "Optimize by remembering earlier values. At 2, need 7 and store 2. At 7, need 2, which is already stored: two different positions have been found.",
                    "Check before insertion: [3] with target 6 must be false; [3,3] with target 6 must be true. The set contains exactly the values strictly before the current index."
                ],
                expected: "true for [2,7,11,15],9; false for [],9. Baseline O(n^2) time/O(1) space; set solution O(n) expected time/O(n) space."
            },
            practice: {
                task: "Under the same bounds, return any pair of distinct zero-based indices, or [] when none exists. Scan left to right, return on the first match, and keep the first index for each value for deterministic tests.",
                cases: [
                    { input: "pairIndices([2,7,11,15],9)", expected: "[0,1]" },
                    { input: "pairIndices([3],6)", expected: "[]" },
                    { input: "pairIndices([3,3],6)", expected: "[0,1]" },
                    { input: "pairIndices([-2,0,2],0)", expected: "[0,2]" }
                ],
                hint: "Use a Map from earlier value to its first index. Look up target minus the current value before storing the current index.",
                solution: "function pairIndices(nums, target) {\n  const first = new Map();\n  for (let i = 0; i < nums.length; i++) {\n    const need = target - nums[i];\n    if (first.has(need)) return [first.get(need), i];\n    if (!first.has(nums[i])) first.set(nums[i], i);\n  }\n  return [];\n}\nThe earlier-index invariant prevents reuse of one position; every valid pair is detected when its later index is visited. Expected O(n) time, O(n) space."
            },
            interview: {
                question: "Why is a single pass enough, and is O(n) a worst-case hash-table guarantee?",
                answer: "When visiting index j, all possible earlier partners are represented in the map, so no second pass is needed. Hash operations are expected constant time, not an unconditional worst-case promise. Sorting with original indices is an O(n log n) alternative with different memory and ordering costs."
            },
            readiness: ["Dry-run empty, one-element, duplicate, negative, and no-pair arrays without reusing an index.", "Write both nested-loop and map approaches and explain why 100000 elements makes about five billion baseline comparisons."]
        },
        detailedContent: [
            {
                title: "Lesson 0: DSA Introduction and How Interviews Are Evaluated",
                content: `Why this matters: coding rounds judge thinking quality, not just final syntax.
Learning Objective: understand the evaluation rubric used in most interviews.
Core Theory: interviewers assess clarity, progression from baseline to optimized, correctness reasoning, and testing discipline.
Diagram (Mermaid):
flowchart LR
A["Understand"] --> B["Baseline"]
B --> C["Optimize"]
C --> D["Code and test"]
Worked Example: an array is an ordered list indexed from zero. For nums=[2,7,11,15] and target=9, return true because positions 0 and 1 contain 2+7=9. Positions must differ: [3], target=6 returns false, but [3,3], target=6 returns true. Allow 0..100000 integers in -1000000..1000000 and a target in that range; the array is not necessarily sorted.
Start with a baseline: inspect each pair (i,j) with j greater than i. Only after understanding this search, use a set of earlier values to avoid rescanning.
Common Mistakes: coding immediately without clarifying constraints.
Recap:
- think before coding
- explain progression clearly
- reserve time for testing
Practice:
- dry-run has_pair_baseline([2,7,11,15],9), has_pair_baseline([3],6), and has_pair_baseline([],0); expected True, False, False`,
                code: `def has_pair_baseline(nums, target):
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] + nums[j] == target:
                return True
    return False`
            },
            {
                title: "Lesson 1: Constraint-Driven Thinking",
                content: `Why this matters: constraints usually reveal the intended algorithm class.
Learning Objective: derive feasible complexity targets from input bounds.
Core Theory: if n is large, quadratic solutions are usually invalid; if data is sorted, two pointers or binary search may apply.
Diagram (Mermaid):
flowchart TD
A["Read constraints"] --> B["Set complexity target"]
B --> C["Choose candidate patterns"]
Worked Example: n up to 100000 suggests O(n) or O(n log n), rarely O(n^2).
Common Mistakes: ignoring duplicate and empty-input behavior.
Recap:
- constraints are first-class signals
- complexity target narrows design space
- edge cases should be listed early
Practice:
- pick feasible complexity for n=200000 and justify`
            },
            {
                title: "Lesson 2: Big-O, Theta, and Practical Cost",
                content: `Why this matters: growth-rate thinking avoids misleading micro-optimizations.
Learning Objective: compare algorithm scalability with precision.
Core Theory: Big-O is upper bound, Theta is tight bound, and constants matter mostly for small n.
Diagram (Mermaid):
flowchart LR
A["Input size"] --> B["Growth class"]
B --> C["Runtime at scale"]
Worked Example: for nums=[2,4,6], the single loop below adds 3 values and returns 12; the nested loops visit 9 ordered index pairs and return 9; the third loop body visits 27 index triples and returns 27. For length n these bodies execute n, n^2, and n^3 times. Accept lengths 0..100 for the triple-loop demonstration; [] returns (0,0,0). This is a growth illustration, not a recommended pair-sum algorithm.
Common Mistakes: treating O(2n) as different from O(n).
Recap:
- prioritize growth class first
- constants matter second
- always state assumptions
Practice:
- predict loop_costs([1,2]) as (3,4,8), then rank O(1), O(log n), O(n), O(n log n), O(n^2), O(n^3)`,
                code: `def loop_costs(nums):
    total = 0
    for x in nums:
        total += x
    pairs = 0
    for _ in nums:
        for _ in nums:
            pairs += 1
    triples = 0
    for _ in nums:
        for _ in nums:
            for _ in nums:
                triples += 1
    return total, pairs, triples`
            },
            {
                title: "Lesson 3: Invariants and Correctness Proof Basics",
                content: `Why this matters: correctness confidence comes from invariants, not guesswork.
Learning Objective: define and maintain loop invariants.
Core Theory: an invariant must hold before and after each iteration and lead to correctness at termination.
Diagram (Mermaid):
flowchart TD
A["Initialize invariant"] --> B["Maintain each iteration"]
B --> C["Terminate and conclude"]
Worked Example: binary search invariant for low and high bounds.
Common Mistakes: proving examples only, not the general case.
Recap:
- invariants build proof skeleton
- proof and complexity are separate checks
- dry run validates implementation details
Practice:
- write an invariant for two-pointer pair search`
            },
            {
                title: "Lesson 4: Baseline-to-Optimized Playbook",
                content: `Why this matters: interviewer trust increases when optimization is systematic.
Learning Objective: identify bottlenecks and apply targeted improvements.
Core Theory: optimize by removing repeated work, narrowing search space, or using better data structures.
Diagram (Mermaid):
flowchart LR
A["Brute force"] --> B["Identify bottleneck"]
B --> C["Apply pattern"]
C --> D["Recalculate complexity"]
Worked Example: duplicate detection from O(n^2) scan to O(n) hash-set pass.
Common Mistakes: changing multiple dimensions at once and losing correctness.
Recap:
- optimize one bottleneck at a time
- verify correctness after each change
- recalculate time and space explicitly
Practice:
- optimize an O(n^2) duplicate check problem`
            },
            {
                title: "Lesson 5: Interview Communication Template",
                content: `Why this matters: concise communication can be a decisive differentiator.
Learning Objective: deliver a complete solution summary in under 30 seconds.
Core Theory: include approach, complexity, trade-offs, and key edge-case behavior.
Worked Example: summarize hash-map two-sum with time O(n) and space O(n).
Common Mistakes: saying optimal without justification.
Recap:
- include both time and space
- mention assumptions and constraints
- explain why alternatives were not chosen
Practice:
- present one solved problem summary aloud`
            },
            {
                title: "Lesson 6: One-Pass State Tracking Example",
                content: `Why this matters: one-pass patterns appear across many categories.
Learning Objective: implement a clean one-pass complement lookup.
Core Theory: tracking visited values in a set enables O(1) average membership checks.
Diagram (Mermaid):
flowchart LR
A["Read value"] --> B["Check complement"]
B --> C{found}
C -- yes --> D["Return"]
C -- no --> E["Store value"]
Worked Example: pair sum existence with a visited set.
Common Mistakes: storing before checking can break index constraints in variant problems.
Recap:
- state order can affect correctness
- one-pass is often enough
- keep logic minimal and testable
Practice:
- return indices instead of boolean`,
                code: `def has_pair_with_sum(nums, target):
    seen = set()
    for x in nums:
        if target - x in seen:
            return True
        seen.add(x)
    return False`
            },
            {
                title: "Lesson 7: Recap and Readiness Gate",
                content: `Why this matters: retention requires retrieval practice, not passive rereading.
Learning Objective: verify you can solve and explain under time pressure.
Core Theory: readiness means you can state constraints, choose pattern, prove correctness, and test quickly.
Recap:
- constrain-first thinking
- baseline then optimize
- invariant-driven correctness
Practice:
- run one 25-minute mock with full explanation`
            }
        ]
    },
    {
        number: "DSA · Module 2",
        title: "Arrays, Strings, Hashing, and Prefix Patterns",
        description: "Deep mastery of the most frequently tested DSA patterns for linear data.",
        duration: "105 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Frequency maps", "Prefix sums", "Sliding window", "Two pointers", "Difference arrays", "String scans", "Range queries", "Edge-case handling"],
        detailedDescription: "This module goes beyond basics and builds robust pattern-level skill for arrays and strings.",
        learningGuide: {
            prerequisites: "Complete the first module's indexed scans and maps. A subarray is contiguous; a substring is a contiguous slice of a string, unlike a subsequence which may skip positions.",
            setup: "Use JavaScript in Node.js 18+ or a browser console. For prefix traces make columns for value, running sum, needed prefix, and counts before insertion.",
            workedExample: {
                problem: "Count contiguous nonempty subarrays summing to k. Length 0..100000; integer values and k in -10000..10000. Input nums=[1,-1,1], k=1; output 3.",
                steps: [
                    "Seed prefix frequency {0:1} for the boundary before index zero. After the first 1, prefix=1, need=0, so add one match.",
                    "After -1, prefix=0, need=-1, so add none; prefix zero now has frequency two.",
                    "After the last 1, prefix=1, need=0, so add two matches. The valid intervals are [0,0], [0,2], and [2,2]. A set would lose multiplicity."
                ],
                expected: "3. Expected O(n) time and O(n) space. Empty input has zero nonempty subarrays; negative numbers mean a positive-only sliding-window rule is invalid."
            },
            practice: {
                task: "Implement countSubarrays(nums,k) under those bounds, returning the count of nonempty contiguous subarrays, including overlapping ones.",
                cases: [
                    { input: "countSubarrays([1,-1,1],1)", expected: "3" },
                    { input: "countSubarrays([0,0],0)", expected: "3" },
                    { input: "countSubarrays([],0)", expected: "0" }
                ],
                hint: "A subarray ending here has sum k exactly when an earlier prefix equals currentPrefix-k. Query before inserting to exclude the empty interval.",
                solution: "function countSubarrays(nums, k) {\n  const counts = new Map([[0, 1]]);\n  let prefix = 0, answer = 0;\n  for (const x of nums) {\n    prefix += x;\n    answer += counts.get(prefix - k) || 0;\n    counts.set(prefix, (counts.get(prefix) || 0) + 1);\n  }\n  return answer;\n}\nEach earlier boundary is counted once for each ending position. At n=100000 the maximum answer is 5000050000, which is exactly representable by a JavaScript Number."
            },
            interview: {
                question: "Why not shrink a sliding window whenever the sum exceeds k?",
                answer: "That rule requires monotonic sums, usually from positive inputs. With [2,-1] and k=1, removing 2 as soon as the sum exceeds 1 loses the valid full interval. Prefix differences handle negative values and zero without that assumption."
            },
            readiness: ["Explain the sentinel prefix and why query-before-insert matters for k=0.", "Trace [0,0],0 and [-1,-1,1],-1 and compare with a nested-loop oracle."]
        },
        detailedContent: [
            {
                title: "Lesson 0: Arrays and Strings in Real Engineering",
                content: `Why this matters: array and string bugs are common in production and interviews.
Learning Objective: choose operations that match performance requirements.
Core Theory: arrays provide O(1) indexing, while string mutation cost depends on language representation.
Diagram (Mermaid):
flowchart LR
A["Contiguous memory"] --> B["Fast indexing"]
B --> C["Linear scans"]
Worked Example: for pieces=["ab","","cd"], join once to return "abcd". Accept 0..100000 pieces and at most 1000000 total characters. Rebuilding a growing immutable string may copy earlier characters repeatedly; collecting pieces then joining makes the intended total-output scan explicit.
Common Mistakes: hidden quadratic behavior from repeated immutable string rebuilds.
Recap:
- choose operations with known complexity
- avoid hidden copies in tight loops
- test index boundaries aggressively
Practice:
- implement build_text(["a","b","c"]) returning "abc" and build_text([]) returning ""; compare total copied characters with repeatedly rebuilding an accumulated prefix`,
                code: `def build_text(pieces):
    return "".join(pieces)`
            },
            {
                title: "Lesson 1: Frequency Counting and Membership",
                content: `Why this matters: hash maps solve a large class of interview tasks quickly.
Learning Objective: apply count maps for duplicates, anagrams, and frequency ranking.
Core Theory: count dictionaries transform repeated scanning into incremental updates.
Diagram (Mermaid):
flowchart TD
A["Read element"] --> B["Update count"]
B --> C["Evaluate condition"]
Worked Example: first unique character with count map and second pass.
Common Mistakes: forgetting to initialize missing keys safely.
Recap:
- count map is a foundational pattern
- two-pass can still be optimal
- map vs set depends on multiplicity
Practice:
- solve valid anagram and explain Unicode caveats`
            },
            {
                title: "Lesson 2: Prefix Sum for Fast Range Queries",
                content: `Why this matters: repeated range queries need precomputation.
Learning Objective: build and query prefix arrays with correct boundaries.
Core Theory: range sum from l to r equals prefix r plus one minus prefix l.
Diagram (Mermaid):
flowchart LR
A["Build prefix once"] --> B["Answer many queries in O(1)"]
Worked Example: immutable range sum API.
Common Mistakes: off-by-one at left boundary zero.
Recap:
- add sentinel zero prefix
- write formula before coding
- prefer precompute for many queries
Practice:
- implement immutable range sum class`,
                code: `class NumArray:
    def __init__(self, nums):
        self.prefix = [0]
        for n in nums:
            self.prefix.append(self.prefix[-1] + n)

    def sum_range(self, left, right):
        return self.prefix[right + 1] - self.prefix[left]`
            },
            {
                title: "Lesson 3: Sliding Window Fixed and Variable",
                content: `Why this matters: sliding windows convert nested loops to linear scans.
Learning Objective: maintain valid window invariants while moving pointers.
Core Theory: fixed window updates by add-right remove-left; variable window grows and shrinks by constraint.
Diagram (Mermaid):
flowchart TD
A["Expand right"] --> B{window valid}
B -- no --> C["Shrink left"]
B -- yes --> D["Record best"]
D --> A
Worked Example: a substring is contiguous. For ASCII text s="abba", the longest substring with no repeated character has length 2 ("ab" or "ba"). Accept length 0..100000; "" returns 0. At the second b, move left past the earlier b; at the final a, never move left backwards.
Common Mistakes: not updating state before moving left pointer.
Recap:
- define one invariant and enforce it
- pointer movement should be monotonic
- update answer only when invariant holds
Practice:
- trace longest_unique("abba")=2, longest_unique("")=0, and longest_unique("aaaa")=1; the map stores each character's last position`,
                code: `def longest_unique(s):
    last = {}
    left = best = 0
    for right, char in enumerate(s):
        left = max(left, last.get(char, -1) + 1)
        best = max(best, right - left + 1)
        last[char] = right
    return best`
            },
            {
                title: "Lesson 4: Two-Pointer on Sorted Data",
                content: `Why this matters: sorted constraints can remove an entire loop.
Learning Objective: apply opposite-direction pointers and duplicate control.
Core Theory: when sum is too small move left, when too large move right.
Diagram (Mermaid):
flowchart LR
A["left and right"] --> B{sum compare target}
B -- small --> C["left plus one"]
B -- large --> D["right minus one"]
Worked Example: two-sum sorted and three-sum with duplicate skipping.
Common Mistakes: skipping duplicate handling in combination problems.
Recap:
- sorted inputs unlock linear scans
- direction of pointer movement follows comparator
- duplicate control affects correctness
Practice:
- implement 3-sum with no duplicate triplets`
            },
            {
                title: "Lesson 5: Difference Array for Batch Updates",
                content: `Why this matters: interval updates appear in scheduling and analytics.
Learning Objective: process many range updates in near linear time.
Core Theory: store delta at start and negative delta at end plus one, then prefix accumulate.
Diagram (Mermaid):
flowchart LR
A["Mark range deltas"] --> B["Prefix accumulation"]
B --> C["Final values"]
Worked Example: meeting room occupancy timeline.
Common Mistakes: forgetting end plus one boundary checks.
Recap:
- difference array is update-first optimization
- final prefix converts events to state
- useful when updates outnumber direct queries
Practice:
- solve car pooling capacity validation`
            },
            {
                title: "Lesson 6: Prefix plus Hashing Capstone",
                content: `Why this matters: combined patterns appear in medium-level interviews.
Learning Objective: count subarrays with target sum in O(n).
Core Theory: running prefix plus frequency map of previous prefixes tracks valid subarray counts.
Diagram (Mermaid):
flowchart LR
A["Update running sum"] --> B["Lookup sum minus target"]
B --> C["Add count"]
C --> D["Store running sum"]
Worked Example: subarray sum equals k.
Common Mistakes: using set instead of count map for multiplicity.
Recap:
- multiplicity requires map counts
- initialize prefix zero frequency one
- this pattern generalizes widely
Practice:
- adapt to longest subarray sum equals k`,
                code: `def subarray_sum(nums, k):
    counts = {0: 1}
    prefix = 0
    ans = 0
    for x in nums:
        prefix += x
        ans += counts.get(prefix - k, 0)
        counts[prefix] = counts.get(prefix, 0) + 1
    return ans`
            },
            {
                title: "Lesson 7: Recap and Drill Pack",
                content: `Why this matters: arrays and strings dominate early and mid interview rounds.
Learning Objective: quickly map prompts to hashing, prefix, window, or pointers.
Recap:
- hashing for membership and frequencies
- prefix for range and cumulative relationships
- window and pointers for linear constraints
Practice:
- complete one problem from each pattern family`
            }
        ]
    },
    {
        number: "DSA · Module 3",
        title: "Linked Lists, Stacks, Queues, and Deques",
        description: "Pointer-safe implementation and high-value ADT patterns used in interviews and systems code.",
        duration: "100 min",
        lessons: "7 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Linked list rewiring", "Fast and slow pointers", "Stack templates", "Queue workflows", "Deque and monotonic queue", "Sentinel nodes", "Common pitfalls"],
        detailedDescription: "This module trains pointer discipline and queue/stack pattern fluency required for robust implementations.",
        learningGuide: {
            prerequisites: "Know arrays and object references. A stack removes the most recently pushed item (LIFO); a queue removes the oldest (FIFO).",
            setup: "Use JavaScript in Node.js 18+ or a browser console. Write the stack after each character before executing the function.",
            workedExample: {
                problem: "Validate a string of only ()[]{} with length 0..100000. Every close must match the latest unmatched open. Input '([])'; output true.",
                steps: [
                    "Read '(' then '[' and push both. The stack from bottom to top is ['(', '['].",
                    "Read ']' and pop '['; then read ')' and pop '('. Both match and the stack ends empty.",
                    "For '([)]', ')' sees '[' at the top, so reject immediately. For '(', reject at the end because an opener remains."
                ],
                expected: "true for '([])' and ''; false for '([)]', '(' and ']'. O(n) time, O(n) maximum stack space."
            },
            practice: {
                task: "Write validBrackets(text) for the bracket-only input contract. Return a boolean, treating an empty string as valid.",
                cases: [
                    { input: "validBrackets('([])')", expected: "true" },
                    { input: "validBrackets('([)]')", expected: "false" },
                    { input: "validBrackets(']')", expected: "false" },
                    { input: "validBrackets('')", expected: "true" }
                ],
                hint: "Map each closing bracket to its opening partner. Checking total counts alone cannot detect crossed nesting.",
                solution: "function validBrackets(text) {\n  const stack = [];\n  const partner = {')': '(', ']': '[', '}': '{'};\n  for (const ch of text) {\n    if ('([{'.includes(ch)) stack.push(ch);\n    else if (stack.pop() !== partner[ch]) return false;\n  }\n  return stack.length === 0;\n}\nUnder the bracket-only contract each pop checks the most recent unmatched opener. Empty-stack pop yields undefined and rejects an unmatched close."
            },
            interview: {
                question: "Can a queue replace this stack? How does this relate to linked-list mutation?",
                answer: "No: nested brackets require the latest opener, not the earliest. Both stacks and linked lists need explicit state invariants; in list reversal, save curr.next before rewiring so the unprocessed suffix remains reachable."
            },
            readiness: ["Explain why equal counts do not make '([)]' valid.", "Reverse a three-node list by drawing prev/current/next, and contrast stack LIFO with queue FIFO."]
        },
        detailedContent: [
            {
                title: "Lesson 0: Pointer Structures and Operation Trade-offs",
                content: `Why this matters: structure choice controls performance and bug surface.
Learning Objective: choose list, stack, queue, or deque by operation profile.
Core Theory: linked structures optimize insert and delete near known nodes; arrays optimize random access.
Diagram (Mermaid):
flowchart LR
A["Operation profile"] --> B["Structure choice"]
B --> C["Complexity outcome"]
Worked Example: queue for task scheduling, stack for parser state.
Common Mistakes: choosing linked list for random indexing workloads.
Recap:
- operation profile first
- pointer updates require careful ordering
- sentinel nodes reduce branch complexity
Practice:
- choose structure for five workload descriptions`
            },
            {
                title: "Lesson 1: Reversing a Linked List Safely",
                content: `Why this matters: pointer rewiring tests mutation correctness discipline.
Learning Objective: reverse singly linked list with invariant tracking.
Core Theory: preserve next pointer before rewiring current node to previous.
Diagram (Mermaid):
flowchart TD
A["store next"] --> B["reverse current link"]
B --> C["advance pointers"]
Worked Example: iterative reverse in O(n) time and O(1) space.
Common Mistakes: losing remainder of list by rewiring too early.
Recap:
- keep next pointer safe
- invariant prev is reversed prefix head
- final prev is new head
Practice:
- reverse nodes in k-group`,
                code: `def reverse_list(head):
    prev = None
    curr = head
    while curr:
        nxt = curr.next
        curr.next = prev
        prev = curr
        curr = nxt
    return prev`
            },
            {
                title: "Lesson 2: Fast and Slow Pointers",
                content: `Why this matters: cycle detection and midpoint tasks rely on dual-speed traversal.
Learning Objective: apply tortoise-hare method for cycle and mid problems.
Core Theory: fast moves two steps, slow moves one step; meeting implies cycle.
Diagram (Mermaid):
flowchart LR
A["slow plus one"] --> C{meet}
B["fast plus two"] --> C
C -- yes --> D["cycle found"]
Worked Example: detect cycle and explain why pointers meet.
Common Mistakes: null checks in wrong order for fast pointer.
Recap:
- two-speed traversal is O(1) extra space
- midpoint policy differs for even length
- cycle entry can be derived after meeting
Practice:
- check if linked list is palindrome`
            },
            {
                title: "Lesson 3: Stack Patterns",
                content: `Why this matters: stack models nested structures and deferred operations.
Learning Objective: solve parenthesis validation and monotonic stack basics.
Core Theory: last-in first-out behavior aligns with nested opening and closing tokens.
Diagram (Mermaid):
flowchart TD
A["read token"] --> B{opening token}
B -- yes --> C["push"]
B -- no --> D["validate with top"]
Worked Example: valid parentheses using match map.
Common Mistakes: forgetting final empty-stack check.
Recap:
- stack depth mirrors nesting depth
- validate each close token immediately
- final stack state matters
Practice:
- evaluate reverse polish notation`
            },
            {
                title: "Lesson 4: Queue, Deque, and Stream Processing",
                content: `Why this matters: real-time systems often process data streams incrementally.
Learning Objective: use deque for O(1) front operations and window summaries.
Core Theory: queue is FIFO; deque supports both ends efficiently.
Diagram (Mermaid):
flowchart LR
A["enqueue"] --> B["dequeue"]
C["appendleft"] --> D["popleft"]
Worked Example: moving average over stream with fixed window.
Common Mistakes: list pop from front causing O(n) degradation.
Recap:
- deque is the standard queue implementation in Python
- stream algorithms should avoid full recomputation
- window bounds must be explicit
Practice:
- implement sliding window maximum skeleton`,
                code: `from collections import deque

class MovingAverage:
    def __init__(self, size):
        self.size = size
        self.q = deque()
        self.total = 0

    def next(self, val):
        self.q.append(val)
        self.total += val
        if len(self.q) > self.size:
            self.total -= self.q.popleft()
        return self.total / len(self.q)`
            },
            {
                title: "Lesson 5: Sentinel Nodes and Bug Prevention",
                content: `Why this matters: edge-case branches are a common source of pointer bugs.
Learning Objective: simplify linked operations using sentinels and guard clauses.
Core Theory: dummy head and tail remove special handling for empty and single-node transitions.
Worked Example: doubly linked list insert and delete with sentinels.
Common Mistakes: not clearing detached node references in mutable structures.
Recap:
- sentinels reduce branch count
- pointer updates should be symmetric
- test empty and one-element cases first
Practice:
- design LRU cache structure with map plus doubly linked list`
            },
            {
                title: "Lesson 6: Recap and Pattern Drill",
                content: `Why this matters: stack and queue patterns combine heavily with tree and graph modules.
Learning Objective: map prompts to linked, stack, queue, or deque solutions quickly.
Recap:
- linked rewiring for mutation tasks
- stack for nested and monotonic behavior
- queue and deque for level and stream workflows
Practice:
- classify ten prompts by primary ADT before coding`
            }
        ]
    },
    {
        number: "DSA · Module 4",
        title: "Recursion, Backtracking, Trees, and Graph Fundamentals",
        description: "Bridge beginner and intermediate DSA with traversal depth, search space control, and graph modeling.",
        duration: "115 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Recursion state model", "Backtracking template", "Tree DFS and BFS", "BST basics", "Graph representation", "Visited-state discipline", "Component search", "Traversal complexity"],
        detailedDescription: "This module introduces recursion and traversal as state-space exploration, building confidence for trees and graph interview questions.",
        learningGuide: {
            prerequisites: "Know stacks, queues, array iteration, and references. Graph vertices are numbered 0..n-1; an undirected edge permits travel in both directions.",
            setup: "Use JavaScript in Node.js 18+ or a browser console. Draw isolated vertices as well as edges; use an explicit stack to avoid recursion-depth failures.",
            workedExample: {
                problem: "Count connected components of an undirected graph, including isolated vertices. n=0..100000, at most 200000 edges with valid endpoints; duplicate edges and self-loops are allowed. Input n=5, edges=[[0,1],[1,2],[3,4]]; output 2.",
                steps: [
                    "Build both adjacency directions. Starting at 0, mark it before pushing; the stack traversal reaches 1 and 2, finishing one component.",
                    "Sweep all vertices: skip already seen 1 and 2. Vertex 3 starts a second traversal which also marks 4.",
                    "With n=3 and edges=[[0,1]], vertex 2 is still a component. A global vertex sweep, not just an edge sweep, counts it."
                ],
                expected: "2 for the sample; n=0 has 0 components. O(n+e) time and space; seen-on-push prevents duplicate-edge work from repeatedly adding the same vertex."
            },
            practice: {
                task: "Implement components(n,edges) for the stated undirected graph contract using iterative DFS.",
                cases: [
                    { input: "components(5,[[0,1],[1,2],[3,4]])", expected: "2" },
                    { input: "components(3,[[0,1],[0,1],[2,2]])", expected: "2" },
                    { input: "components(0,[])", expected: "0" },
                    { input: "components(3,[])", expected: "3" }
                ],
                hint: "The outer loop discovers new components; the inner traversal only marks one component.",
                solution: "function components(n, edges) {\n  const graph = Array.from({length: n}, () => []);\n  for (const [u,v] of edges) { graph[u].push(v); graph[v].push(u); }\n  const seen = new Set();\n  let answer = 0;\n  for (let start = 0; start < n; start++) {\n    if (seen.has(start)) continue;\n    answer++;\n    const stack = [start]; seen.add(start);\n    while (stack.length) {\n      const u = stack.pop();\n      for (const v of graph[u]) {\n        if (!seen.has(v)) { seen.add(v); stack.push(v); }\n      }\n    }\n  }\n  return answer;\n}\nEach vertex starts at most one traversal and each adjacency entry is inspected once."
            },
            interview: {
                question: "Would this compute strongly connected components in a directed graph?",
                answer: "No. Following outgoing edges is not enough to establish mutual reachability, and inserting reverse edges changes the problem. Strong components need a directed algorithm such as Kosaraju or Tarjan. BFS and DFS both suffice for this undirected task."
            },
            readiness: ["Trace cycles, isolated vertices, self-loops, and the empty graph without double-counting.", "Explain iterative DFS versus recursive depth limits and why a tree's inorder traversal is sorted only under BST ordering."]
        },
        detailedContent: [
            {
                title: "Lesson 0: Recursion as State Transition",
                content: `Why this matters: recursion becomes easy when state is explicit.
Learning Objective: define state, decisions, base case, and return value.
Core Theory: recursive calls represent transitions in a decision tree.
Diagram (Mermaid):
flowchart TD
A["state"] --> B["choose option"]
B --> C["recurse"]
C --> D["combine result"]
Worked Example: factorial and simple depth-first traversal.
Common Mistakes: unclear base cases leading to infinite recursion.
Recap:
- state and base case first
- recursion tree explains complexity
- return contract must be explicit
Practice:
- define recursion template for sum of tree nodes`
            },
            {
                title: "Lesson 1: Backtracking with Undo Discipline",
                content: `Why this matters: combinatorial tasks depend on clean choose-recurse-undo logic.
Learning Objective: implement backtracking with predictable state restoration.
Core Theory: each branch mutates state, explores, then rolls back to previous state.
Diagram (Mermaid):
flowchart LR
A["choose"] --> B["recurse"]
B --> C["undo"]
C --> D["next choice"]
Worked Example: subsets generation and combination sum.
Common Mistakes: forgetting to undo mutable state changes.
Recap:
- mutation and rollback are paired operations
- pruning improves exponential search
- deterministic order helps debugging
Practice:
- generate all subsets of unique numbers`
            },
            {
                title: "Lesson 2: Tree Traversal Orders",
                content: `Why this matters: traversal order determines what information is available when.
Learning Objective: apply preorder, inorder, postorder, and level-order correctly.
Core Theory: preorder for root-first workflows, inorder for BST sorted output, postorder for bottom-up aggregation.
Diagram (Mermaid):
flowchart LR
A["preorder"] --> B["root left right"]
C["inorder"] --> D["left root right"]
E["postorder"] --> F["left right root"]
Worked Example: expression tree evaluation with postorder.
Common Mistakes: assuming inorder sorted output for non-BST trees.
Recap:
- traversal order must match objective
- DFS and BFS have different memory profiles
- level-order uses queue boundaries
Practice:
- produce all traversals for a sample binary tree`
            },
            {
                title: "Lesson 3: BFS on Trees and Graphs",
                content: `Why this matters: BFS gives shortest path in unweighted graphs and level-based tree insights.
Learning Objective: process frontier layers with queue and visited controls.
Core Theory: mark visited when enqueuing to avoid duplicate work.
Diagram (Mermaid):
flowchart TD
A["enqueue start"] --> B["dequeue"]
B --> C["enqueue unvisited neighbors"]
C --> B
Worked Example: shortest path in grid with obstacles.
Common Mistakes: marking visited too late and enqueueing duplicates.
Recap:
- BFS is layer-based exploration
- queue size snapshots define levels
- visited strategy controls complexity
Practice:
- solve minimum depth of binary tree`
            },
            {
                title: "Lesson 4: Graph Representation and Traversal",
                content: `Why this matters: many interviews begin by asking for graph modeling choices.
Learning Objective: build adjacency list from edges and traverse safely.
Core Theory: adjacency list is memory-efficient for sparse graphs; adjacency matrix is simpler but heavier.
Diagram (Mermaid):
flowchart LR
A["edge list"] --> B["adjacency list"]
B --> C["DFS or BFS"]
Worked Example: count connected components in undirected graph.
Common Mistakes: forgetting to add both directions for undirected edges.
Recap:
- choose representation by graph density
- directed vs undirected changes edge insertion
- component counting needs full node sweep
Practice:
- build adjacency list from edge input`,
                code: `from collections import defaultdict

def build_graph(n, edges, directed=False):
    g = defaultdict(list)
    for u, v in edges:
        g[u].append(v)
        if not directed:
            g[v].append(u)
    for i in range(n):
        g[i]
    return g`
            },
            {
                title: "Lesson 5: BST and Heap Intuition",
                content: `Why this matters: interviewers often test tree invariants and priority-based retrieval.
Learning Objective: distinguish BST search ordering from heap priority ordering.
Core Theory: BST supports ordered queries; heap supports repeated min or max extraction.
Diagram (Mermaid):
flowchart LR
A["BST invariant"] --> B["ordered lookup"]
C["heap invariant"] --> D["priority extraction"]
Worked Example: kth smallest in BST versus kth largest with min-heap.
Common Mistakes: expecting sorted traversal output from heap structure.
Recap:
- BST and heap solve different query families
- invariants define valid operations
- complexity depends on tree balance or heap size
Practice:
- compare BST and heap for top-k problems`
            },
            {
                title: "Lesson 6: Complexity and Recursion Depth Trade-offs",
                content: `Why this matters: recursion depth can fail on large skewed inputs.
Learning Objective: choose recursive or iterative traversal based on depth risk.
Core Theory: recursive DFS uses call stack O(height), iterative DFS uses explicit stack with similar asymptotic memory.
Worked Example: skewed tree traversal stack overflow mitigation.
Common Mistakes: ignoring recursion limit for worst-case tree shape.
Recap:
- asymptotic complexity and practical limits both matter
- iterative alternatives can improve safety
- choose method consciously
Practice:
- compute sum_tree on a tree with root 4, left child 2, right child 7; expected 13. Accept an empty tree (0) or up to 100000 nodes with integer values; use an explicit stack for a skewed tree`,
                code: `def sum_tree(root):
    stack = [root] if root is not None else []
    total = 0
    while stack:
        node = stack.pop()
        total += node.val
        if node.right is not None:
            stack.append(node.right)
        if node.left is not None:
            stack.append(node.left)
    return total`
            },
            {
                title: "Lesson 7: Recap and Readiness Check",
                content: `Why this matters: this module unlocks graph, DP, and advanced interview patterns.
Learning Objective: verify you can model and traverse state spaces reliably.
Recap:
- recursion and backtracking as state transitions
- BFS and DFS traversal discipline
- graph and tree invariants drive correctness
Practice:
- run one tree and one graph problem in timed mode`
            }
        ]
    }
];

courseData.dsaInterview = [
    {
        number: "DSA · Module 5",
        title: "Dynamic Programming Without Memorization",
        description: "Derive DP from first principles with state-transition reasoning and robust implementation patterns.",
        duration: "120 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["DP applicability", "State design", "Memoization", "Tabulation", "Knapsack", "String DP", "Space optimization", "DP debugging"],
        detailedDescription: "This module demystifies DP by focusing on state clarity, transitions, and conversion between recursive and iterative forms.",
        learningGuide: {
            prerequisites: "Know arrays, loops, recursion base cases, and minimum comparisons. Dynamic programming (DP) stores answers for repeated smaller states.",
            setup: "Use JavaScript in Node.js 18+ or a browser console. Draw a table indexed by amount; Infinity means unreachable, not zero coins.",
            workedExample: {
                problem: "Minimum coins with unlimited reuse: coins are distinct positive integers 1..10000, at most 100 types; amount is 0..10000. Return -1 if impossible. Input coins=[1,3,4], amount=6; output 2.",
                steps: [
                    "Define dp[a] as the fewest coins totaling exactly a. Set dp[0]=0 and all other entries to Infinity.",
                    "For a=1..6, consider every coin c<=a and dp[a-c]+1. The table becomes [0,1,2,1,1,2,2].",
                    "At 6, two 3s beat greedy's 4+1+1. If no predecessor is reachable, retain Infinity and eventually return -1."
                ],
                expected: "2, from 3+3; O(amount * numberOfCoins) time and O(amount) space. Amount zero needs zero coins, including with an empty coin list."
            },
            practice: {
                task: "Write minCoins(coins,amount) for the same unlimited positive-coin contract, returning the minimum count or -1.",
                cases: [
                    { input: "minCoins([1,3,4],6)", expected: "2" },
                    { input: "minCoins([2],3)", expected: "-1" },
                    { input: "minCoins([],0)", expected: "0" },
                    { input: "minCoins([],4)", expected: "-1" }
                ],
                hint: "Loop through amounts in increasing order so every smaller dependency has already been solved.",
                solution: "function minCoins(coins, amount) {\n  const dp = Array(amount + 1).fill(Infinity);\n  dp[0] = 0;\n  for (let a = 1; a <= amount; a++) {\n    for (const coin of coins) {\n      if (coin <= a) dp[a] = Math.min(dp[a], dp[a - coin] + 1);\n    }\n  }\n  return dp[amount] === Infinity ? -1 : dp[amount];\n}\nEvery solution has a last coin; taking the minimum over those last coins covers all solutions. Strictly positive coins make dependencies smaller and avoid cycles."
            },
            interview: {
                question: "Why does a zero-filled table break this recurrence? What changes for single-use coins?",
                answer: "Zero would falsely claim that unreachable positive amounts cost no coins. Infinity preserves impossibility through addition. For single-use coins, process coins as the outer loop and amounts descending, so a coin cannot read its own newly updated states."
            },
            readiness: ["Derive the state, base case, recurrence, and traversal order before coding.", "Explain the [1,3,4],6 greedy counterexample and test unreachable and zero-amount states."]
        },
        detailedContent: [
            {
                title: "Lesson 0: When DP Applies",
                content: `Why this matters: wrong paradigm choice wastes interview time.
Learning Objective: identify overlapping subproblems and optimal substructure.
Core Theory: DP is suitable when repeated states occur and optimal solution can be built from optimal subsolutions.
Diagram (Mermaid):
flowchart TD
A["Problem"] --> B{overlap present}
B -- yes --> C{optimal substructure}
C -- yes --> D["Use DP"]
Worked Example: climbing stairs and coin change.
Common Mistakes: forcing DP where greedy is sufficient.
Recap:
- DP requires reusable states
- define state before coding
- not every optimization problem is DP
Practice:
- classify five problems as DP or non-DP`
            },
            {
                title: "Lesson 1: State and Transition Design",
                content: `Why this matters: unclear state definitions cause most DP failures.
Learning Objective: express minimal complete state and recurrence relation.
Core Theory: state captures exactly what future decisions need; transition computes current from smaller states.
Diagram (Mermaid):
flowchart LR
A["Define state"] --> B["Write transition"]
B --> C["Set base cases"]
Worked Example: house robber with dp i as best till index i.
Common Mistakes: including unnecessary dimensions that inflate complexity.
Recap:
- minimal state improves clarity and performance
- base cases anchor recurrence
- transitions must respect dependencies
Practice:
- define state for longest increasing subsequence`
            },
            {
                title: "Lesson 2: Memoization to Tabulation",
                content: `Why this matters: interviews may request iterative conversion.
Learning Objective: convert top-down memoized recursion to bottom-up table.
Core Theory: dependency graph from recursion determines loop ordering for tabulation.
Diagram (Mermaid):
flowchart TD
A["memo recursion"] --> B["dependency order"]
B --> C["tabulation loops"]
Worked Example: minimum cost climbing stairs.
Common Mistakes: wrong iteration order breaking dependencies.
Recap:
- memo is easier to derive
- table is often easier to optimize
- dependency direction controls loops
Practice:
- convert Fibonacci memo to iterative`,
                code: `def fib(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b`
            },
            {
                title: "Lesson 3: Knapsack and Subset DP",
                content: `Why this matters: many medium interview questions are knapsack variants.
Learning Objective: apply include-exclude transitions with capacity constraints.
Core Theory: state can represent best value or feasibility for prefix items and capacity.
Diagram (Mermaid):
flowchart LR
A["skip item"] --> C["best state"]
B["take item"] --> C
Worked Example: partition equal subset sum with boolean DP.
Common Mistakes: wrong capacity loop direction in compressed 0-1 DP.
Recap:
- include-exclude is core knapsack idea
- loop direction matters for item reuse
- feasibility DP differs from max-value DP
Practice:
- solve target sum as transformed subset problem`
            },
            {
                title: "Lesson 4: String DP Fundamentals",
                content: `Why this matters: edit and sequence problems are high-frequency interview topics.
Learning Objective: use two-dimensional prefix states for sequence comparisons.
Core Theory: dp i j often means answer for first i chars of one string and first j of another.
Diagram (Mermaid):
flowchart LR
A["prefix i"] --> C["state i j"]
B["prefix j"] --> C
Worked Example: longest common subsequence recurrence.
Common Mistakes: mixing subsequence and substring constraints.
Recap:
- prefix framing is reliable
- base row and column initialization is critical
- understand transition cases clearly
Practice:
- implement edit distance`
            },
            {
                title: "Lesson 5: Space Optimization and Trade-offs",
                content: `Why this matters: memory limits can fail otherwise correct solutions.
Learning Objective: reduce table memory where recurrence uses limited history.
Core Theory: rolling arrays and scalar compression are valid when dependencies are local.
Worked Example: on a 3-row, 2-column grid, move only right or down from top-left to bottom-right with no obstacles. The 2D recurrence is paths[r][c]=paths[r-1][c]+paths[r][c-1], with first row and column equal to 1. Rolling storage starts [1,1], then becomes [1,2] and [1,3], returning 3.
Common Mistakes: overwriting needed previous values.
Recap:
- optimize space after correct recurrence is established
- update order matters in-place
- readability trade-offs should be considered
Practice:
- implement unique_paths(rows,cols) for dimensions 1..100; unique_paths(3,2)=3 and unique_paths(1,1)=1. In each update dp[c] is the old row's value and dp[c-1] is the new row's left neighbor`,
                code: `def unique_paths(rows, cols):
    dp = [1] * cols
    for _ in range(1, rows):
        for c in range(1, cols):
            dp[c] += dp[c - 1]
    return dp[-1]`
            },
            {
                title: "Lesson 6: DP Debugging Framework",
                content: `Why this matters: DP bugs are often subtle indexing or base-case errors.
Learning Objective: debug DP systematically using small-state tables.
Core Theory: print minimal table slices and verify transition expectations on tiny inputs.
Worked Example: a coin-change table initialized entirely to zero returns 1 for coins=[2], amount=3, even though 3 is unreachable. The required base is dp[0]=0 with all other states infinity. See this module's guide for the complete recurrence and solution.
Common Mistakes: testing only one sample and assuming transition is correct.
Recap:
- debug with tiny controllable inputs
- verify each transition branch
- compare memo and tab outputs for consistency
Practice:
- manually trace the zero-filled-table bug on [2],3, then verify the guide's corrected solution returns -1 and returns 0 for [2],0`
            },
            {
                title: "Lesson 7: Recap and Interview Drills",
                content: `Why this matters: DP confidence is a major interview differentiator.
Learning Objective: solve DP problems with state-first explanation under time pressure.
Recap:
- identify DP applicability quickly
- define state and transition cleanly
- optimize after correctness
Practice:
- complete one 1D DP and one 2D DP problem timed`
            }
        ]
    },
    {
        number: "DSA · Module 6",
        title: "Advanced Graphs, Greedy, and Union-Find",
        description: "High-value patterns for stronger interview rounds: ordering, shortest paths, and dynamic connectivity.",
        duration: "115 min",
        lessons: "8 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Topological sort", "Shortest path", "Greedy proofs", "Minimum spanning tree", "Union-Find", "Cycle detection", "Weighted trade-offs", "Interview walkthrough"],
        detailedDescription: "This module strengthens algorithm selection and proof quality for graph and greedy-heavy interviews.",
        learningGuide: {
            prerequisites: "Know adjacency lists, queue traversal, and directed versus undirected edges. Indegree counts incoming edges; a cycle makes a prerequisite order impossible.",
            setup: "Use JavaScript in Node.js 18+ or a browser console. Draw arrows from prerequisite to dependent, and track a queue using an index rather than repeated array shifting.",
            workedExample: {
                problem: "Return a course order for n=0..100000 and up to 200000 directed edges [prerequisite,dependent] with valid endpoints, or [] for a cycle. Any valid order is accepted. Input n=4, edges=[[0,1],[0,2],[1,3],[2,3]].",
                steps: [
                    "Indegrees start [0,1,1,2]. Put course 0 in the queue and emit it; removing its outgoing edges makes 1 and 2 eligible.",
                    "Emit 1 and 2, reducing course 3's indegree from 2 to zero. Emit 3; one valid order is [0,1,2,3].",
                    "For [[0,1],[1,0]], no vertex starts with zero indegree. Fewer than n emitted vertices means a cycle; return []."
                ],
                expected: "A length-4 order with 0 before 1 and 2 and both before 3. O(n+e) time and space. Duplicate edges are counted and removed symmetrically; self-loops are cycles."
            },
            practice: {
                task: "Implement courseOrder(n,edges) with Kahn's algorithm. Initialize zero-indegree vertices ascending and visit outgoing edges in input order to reproduce the sample order.",
                cases: [
                    { input: "courseOrder(4,[[0,1],[0,2],[1,3],[2,3]])", expected: "[0,1,2,3]" },
                    { input: "courseOrder(2,[[0,1],[1,0]])", expected: "[]" },
                    { input: "courseOrder(3,[])", expected: "[0,1,2]" },
                    { input: "courseOrder(1,[[0,0]])", expected: "[]" }
                ],
                hint: "A zero-indegree course has no remaining prerequisites. Count emitted vertices; an empty queue alone does not prove success.",
                solution: "function courseOrder(n, edges) {\n  const graph = Array.from({length: n}, () => []), indegree = Array(n).fill(0);\n  for (const [u,v] of edges) { graph[u].push(v); indegree[v]++; }\n  const queue = [];\n  for (let i = 0; i < n; i++) if (indegree[i] === 0) queue.push(i);\n  const order = [];\n  for (let head = 0; head < queue.length; head++) {\n    const u = queue[head]; order.push(u);\n    for (const v of graph[u]) if (--indegree[v] === 0) queue.push(v);\n  }\n  return order.length === n ? order : [];\n}\nEach emitted vertex has no prerequisites in the remaining graph. A nonempty remainder with no zero-indegree vertex contains a directed cycle."
            },
            interview: {
                question: "When would you choose BFS, Dijkstra, or Union-Find instead?",
                answer: "BFS computes shortest hop counts for unweighted edges; Dijkstra handles nonnegative edge costs, not negative ones. Union-Find answers merge-only undirected connectivity, not directed prerequisite ordering or shortest paths."
            },
            readiness: ["Detect a self-loop and a disconnected cyclic component using the emitted-count check.", "Explain why this order need not be unique and state the edge-direction convention explicitly."]
        },
        detailedContent: [
            {
                title: "Lesson 0: Directed Dependencies and Topological Order",
                content: `Why this matters: dependency ordering appears in build systems and workflows.
Learning Objective: detect cycles and produce valid DAG ordering.
Core Theory: Kahn algorithm repeatedly processes nodes with zero indegree.
Diagram (Mermaid):
flowchart TD
A["Compute indegree"] --> B["Queue zero indegree"]
B --> C["Pop and append"]
C --> D["Reduce neighbor indegree"]
D --> B
Worked Example: course schedule ordering.
Common Mistakes: forgetting to verify processed node count for cycle detection.
Recap:
- topo sort requires DAG
- indegree queue method is robust
- processed count validates feasibility
Practice:
- return empty when cycle exists`
            },
            {
                title: "Lesson 1: Shortest Path Strategy Selection",
                content: `Why this matters: shortest path method depends on edge properties.
Learning Objective: choose BFS or Dijkstra based on weighted constraints.
Core Theory: BFS for unweighted edges, Dijkstra for non-negative weighted edges.
Diagram (Mermaid):
flowchart LR
A["Path problem"] --> B{weighted edges}
B -- no --> C["BFS"]
B -- yes --> D["Dijkstra"]
Worked Example: network delay time with priority queue.
Common Mistakes: using Dijkstra with negative edges.
Recap:
- edge model decides algorithm
- relaxation updates best-known distances
- stale heap entries should be skipped
Practice:
- compare BFS and Dijkstra on two scenarios`
            },
            {
                title: "Lesson 2: Greedy Correctness Principles",
                content: `Why this matters: greedy is accepted only with a correctness argument.
Learning Objective: explain exchange argument and cut-property intuition.
Core Theory: local choices are valid only if replacing them in any optimal solution does not worsen result.
Diagram (Mermaid):
flowchart LR
A["Local best choice"] --> B["Exchange argument"]
B --> C["Global optimum preserved"]
Worked Example: interval scheduling by earliest finishing time.
Common Mistakes: assuming greedy works because it feels intuitive.
Recap:
- greedy needs proof sketch
- look for counterexamples early
- justify with structure, not confidence
Practice:
- provide proof idea for activity selection`
            },
            {
                title: "Lesson 3: Union-Find in Practice",
                content: `Why this matters: DSU solves connectivity updates efficiently.
Learning Objective: implement find with path compression and union by rank.
Core Theory: path compression flattens trees, making repeated finds fast.
Diagram (Mermaid):
flowchart TD
A["find roots"] --> B{same root}
B -- no --> C["union by rank"]
Worked Example: redundant connection detection.
Common Mistakes: forgetting rank updates on equal-rank union.
Recap:
- DSU is ideal for merge-only connectivity
- compression plus rank improves efficiency
- track component count when needed
Practice:
- dynamic islands count with DSU`,
                code: `class DSU:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True`
            },
            {
                title: "Lesson 4: Minimum Spanning Tree Basics",
                content: `Why this matters: MST appears in network design and optimization interviews.
Learning Objective: compare Kruskal and Prim at a high level.
Core Theory: Kruskal sorts edges and unions components; Prim grows from a seed node using frontier edges.
Diagram (Mermaid):
flowchart LR
A["Sort edges"] --> B["Take smallest safe edge"]
B --> C["Union components"]
Worked Example: connect cities with minimal total cost.
Common Mistakes: selecting edges that create cycles.
Recap:
- MST applies to weighted undirected connected graphs
- cycle checks are mandatory
- DSU naturally fits Kruskal
Practice:
- implement Kruskal skeleton`
            },
            {
                title: "Lesson 5: Complexity and Trade-off Table",
                content: `Why this matters: algorithm choice should be explicit and defensible.
Learning Objective: communicate runtime and memory trade-offs among graph methods.
Core Theory: adjacency list traversals are O V plus E; Dijkstra with heap is O V plus E times log V.
Worked Example: choose method for sparse versus dense graph workload.
Common Mistakes: quoting complexity for one representation while using another.
Recap:
- representation impacts complexity
- weighted and directed flags affect method choice
- summarize both time and space
Practice:
- build method-selection table for five graph prompts`
            },
            {
                title: "Lesson 6: End-to-End Interview Simulation",
                content: `Why this matters: integration under pressure is the true challenge.
Learning Objective: run full interview flow for a graph problem.
Core Theory: success requires clear assumptions, algorithm rationale, and focused tests.
Worked Example: solve course schedule with cycle detection and ordering.
Common Mistakes: coding before deciding directed versus undirected model.
Recap:
- model accurately first
- choose algorithm by constraints
- test cycle and disconnected cases
Practice:
- perform one narrated mock on a graph problem`
            },
            {
                title: "Lesson 7: Recap and Drill Set",
                content: `Why this matters: these patterns appear frequently in stronger company rounds.
Learning Objective: identify graph and greedy templates quickly.
Recap:
- topo for dependencies
- Dijkstra for non-negative weighted shortest path
- DSU for dynamic connectivity
Practice:
- solve one topo, one shortest path, and one DSU problem`
            }
        ]
    },
    {
        number: "DSA · Module 7",
        title: "Interview Strategy: Communication, Dry Run, and Trade-offs",
        description: "Operational excellence for coding rounds: clarity, confidence, and low-bug execution.",
        duration: "75 min",
        lessons: "7 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Clarifying questions", "Think-aloud structure", "Timeboxing", "Dry runs", "Complexity narration", "Bug recovery", "Decision trade-offs"],
        detailedDescription: "This module converts algorithm knowledge into repeatable interview performance habits.",
        learningGuide: {
            prerequisites: "Know sorted arrays, loop invariants, and logarithmic search. Be comfortable explaining an algorithm while tracing a small input.",
            setup: "Use JavaScript in Node.js 18+ or a browser console and a 40-minute timer: 5 minutes clarify, 8 baseline/optimize, 17 code, 7 test, 3 summarize. Adapt to the interviewer's format.",
            workedExample: {
                problem: "Find the first index of target in a sorted nondecreasing integer array, or -1. Length 0..100000, values and target within +/-1000000. Input [1,2,2,4], target=2; output 1.",
                steps: [
                    "Clarify that duplicates require the first occurrence and the input must remain unchanged. A scan is O(n); sorted order permits a lower-bound search.",
                    "Use half-open bounds [lo,hi), initially [0,4). mid=2 contains 2, so hi=2; mid=1 contains 2, so hi=1; mid=0 contains 1, so lo=1.",
                    "Bounds meet at 1. Verify that this index exists and equals target; then return 1. Test an absent target rather than returning the insertion position blindly."
                ],
                expected: "1 in O(log n) time/O(1) extra space; absent targets return -1. The invariant is values before lo are below target and values at or beyond hi are at least target."
            },
            practice: {
                task: "Implement firstIndex(nums,target) and narrate the duplicate, empty, and missing-target tests. Do not mutate the sorted input.",
                cases: [
                    { input: "firstIndex([1,2,2,4],2)", expected: "1" },
                    { input: "firstIndex([2,2,2],2)", expected: "0" },
                    { input: "firstIndex([],2)", expected: "-1" },
                    { input: "firstIndex([1,3],2)", expected: "-1" }
                ],
                hint: "On equality, keep searching left by setting hi=mid; do not immediately return mid.",
                solution: "function firstIndex(nums, target) {\n  let lo = 0, hi = nums.length;\n  while (lo < hi) {\n    const mid = lo + Math.floor((hi - lo) / 2);\n    if (nums[mid] < target) lo = mid + 1;\n    else hi = mid;\n  }\n  return lo < nums.length && nums[lo] === target ? lo : -1;\n}\nEach step shrinks [lo,hi). The final equality check distinguishes a real match from a mere insertion point. Summary: logarithmic comparisons, constant space, no mutation."
            },
            interview: {
                question: "Your implementation returns index 2 for [2,2,2]. How do you recover without rewriting?",
                answer: "Reduce the failure to [2,2], restate the first-occurrence contract, and inspect the equality branch. Replace return-mid with hi=mid, then rerun duplicates, empty input, and missing targets. Explain the violated invariant rather than silently patching."
            },
            readiness: ["Deliver a 30-second summary including constraints, invariant, complexity, and one edge case.", "Finish a timed mock with a recorded failing test, smallest fix, and regression check rather than only a solved count."]
        },
        detailedContent: [
            {
                title: "Lesson 0: The 40-Minute Round Blueprint",
                content: `Why this matters: unmanaged time causes avoidable failures.
Learning Objective: use a fixed round timeline with checkpoints.
Core Theory: divide round into understand, baseline, optimize, implement, test, and summarize phases.
Diagram (Mermaid):
flowchart LR
A["Understand"] --> B["Baseline"]
B --> C["Optimize"]
C --> D["Implement"]
D --> E["Test and summarize"]
Worked Example: minute-by-minute plan for a medium difficulty question.
Common Mistakes: spending too long polishing brute-force solution.
Recap:
- timebox each phase
- keep interviewer aligned with your plan
- preserve final testing window
Practice:
- run a timed 40-minute simulation`
            },
            {
                title: "Lesson 1: Clarifying Questions that Increase Signal",
                content: `Why this matters: good questions prevent wrong assumptions.
Learning Objective: ask concise clarifications on constraints and expected behavior.
Core Theory: clarify input bounds, duplicates, sorting guarantees, mutability, and output tie rules.
Worked Example: tie-breaking policy in top-k and interval overlap problems.
Common Mistakes: asking generic questions without impact on approach.
Recap:
- ask only decision-relevant questions
- restate assumptions before coding
- confirm edge-case expectations
Practice:
- list three clarifying questions for each of five prompts`
            },
            {
                title: "Lesson 2: Think-Aloud Without Noise",
                content: `Why this matters: communication quality strongly affects interviewer trust.
Learning Objective: narrate milestones instead of every line.
Core Theory: speak at transitions: model selection, optimization switch, complexity summary, and test outcomes.
Diagram (Mermaid):
flowchart TD
A["State plan"] --> B["Explain key transition"]
B --> C["Summarize complexity"]
Worked Example: moving from sort-based baseline to hash-based linear pass.
Common Mistakes: long silence or excessive commentary on trivial syntax.
Recap:
- communicate decisions, not keystrokes
- summarize at major checkpoints
- keep language precise and short
Practice:
- record a two-minute think-aloud for one solved problem`
            },
            {
                title: "Lesson 3: Dry Run and Edge-Case Matrix",
                content: `Why this matters: most wrong answers fail on untested boundaries.
Learning Objective: execute a compact but complete test matrix quickly.
Core Theory: always include empty input, single element, duplicates, extremes, and adversarial arrangement.
Diagram (Mermaid):
flowchart LR
A["Happy path"] --> B["Boundary cases"]
B --> C["Adversarial case"]
C --> D["Retest after fixes"]
Worked Example: binary search boundaries on all-equal arrays.
Common Mistakes: testing only prompt example.
Recap:
- test matrix should be habitual
- adversarial cases reveal invariant bugs
- retest after every patch
Practice:
- create a reusable dry-run checklist`
            },
            {
                title: "Lesson 4: Complexity and Trade-off Storytelling",
                content: `Why this matters: a correct solution still needs clear engineering justification.
Learning Objective: present time-space trade-offs and why your choice is practical.
Core Theory: summarize dominant operations, memory overhead, and alternatives considered.
Worked Example: hash map O n memory versus sorting O n log n lower overhead options.
Common Mistakes: saying optimal with no supporting argument.
Recap:
- always include both time and space
- mention assumptions explicitly
- justify approach in context of constraints
Practice:
- write one-paragraph complexity summary for three solved problems`
            },
            {
                title: "Lesson 5: Debug Recovery Under Pressure",
                content: `Why this matters: interviewers observe recovery behavior, not perfection.
Learning Objective: isolate and fix bugs with minimal rewrite.
Core Theory: shrink failing case, identify violated invariant, patch smallest surface, rerun matrix.
Worked Example: off-by-one fix in sliding-window left pointer update.
Common Mistakes: restarting implementation without diagnosing cause.
Recap:
- reduce failing input first
- patch minimally and verify broadly
- narrate recovery calmly
Practice:
- intentionally inject and fix one boundary bug`
            },
            {
                title: "Lesson 6: Recap and Mock Checklist",
                content: `Why this matters: this module turns knowledge into reliable execution.
Learning Objective: run full round protocol consistently.
Recap:
- clarify early
- communicate at milestones
- dry run and complexity summary are mandatory
Practice:
- run two mock rounds with rubric scoring`
            }
        ]
    },
    {
        number: "DSA · Module 8",
        title: "90-Day DSA Roadmap and Practice Engine",
        description: "A measured, outcome-driven training plan from fundamentals to interview readiness.",
        duration: "70 min",
        lessons: "7 lessons",
        isNew: true,
        isLocked: false,
        topics: ["Weekly cadence", "Revision loops", "Pattern rotation", "Mock rounds", "Metrics dashboard", "Weakness targeting", "Final readiness gate"],
        detailedDescription: "This module operationalizes preparation with milestones, feedback loops, and readiness metrics that reflect real interview performance.",
        learningGuide: {
            prerequisites: "Complete basic array, traversal, and DP exercises. Understand that a preparation schedule is adjustable practice, not an offer guarantee.",
            setup: "Use a notebook plus JavaScript in Node.js 18+ or a browser console. Reserve five 45-minute sessions and one 40-minute mock per week; use the remaining day for rest or catch-up.",
            workedExample: {
                problem: "Create deterministic spaced-review days for completed exercises: pair-sum solved on day 1, components on day 4. Review at offsets 3,7,21 within a horizon of day 14 (inclusive).",
                steps: [
                    "Pair-sum is due on days 4,8,22; keep 4 and 8 and exclude 22 beyond the horizon.",
                    "Components is due on days 7,11,25; keep 7 and 11. Sort all retained reviews by day, then by exercise name on ties.",
                    "On each due day, solve from a blank file and record hint use, correctness, and bug cause. A failed recall earns a repair session; do not erase scheduled reviews."
                ],
                expected: "[{day:4,name:'pair-sum'},{day:7,name:'components'},{day:8,name:'pair-sum'},{day:11,name:'components'}]. Days 1-30: scans/traversals; 31-60: DP/graphs; 61-76: mixed mocks; 77-90: weak-pattern recall and taper."
            },
            practice: {
                task: "Implement reviewDays(solved,horizon). Each record has a unique name and integer solved day >=1; at most 10000 records, horizon 1..365. Return reviews at offsets 3,7,21 within the horizon, ordered by day then name using lexical comparison.",
                cases: [
                    { input: "reviewDays([{name:'pair-sum',day:1},{name:'components',day:4}],14)", expected: "[{day:4,name:'pair-sum'},{day:7,name:'components'},{day:8,name:'pair-sum'},{day:11,name:'components'}]" },
                    { input: "reviewDays([{name:'dp',day:10}],12)", expected: "[]" },
                    { input: "reviewDays([],90)", expected: "[]" },
                    { input: "reviewDays([{name:'b',day:1},{name:'a',day:1}],4)", expected: "[{day:4,name:'a'},{day:4,name:'b'}]" }
                ],
                hint: "Generate at most three records per exercise, filter by horizon, then sort with an explicit name tie-breaker.",
                solution: "function reviewDays(solved, horizon) {\n  const reviews = [];\n  for (const item of solved) {\n    for (const offset of [3,7,21]) {\n      const day = item.day + offset;\n      if (day <= horizon) reviews.push({day, name: item.name});\n    }\n  }\n  return reviews.sort((a,b) => a.day - b.day || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));\n}\nFor m exercises this uses O(m log m) time and O(m) space. Weekly: Monday pair-sum/prefix, Tuesday brackets/trees, Wednesday components/topo, Thursday min-coins, Friday scheduled recall, Saturday mock plus one repair, Sunday buffer."
            },
            interview: {
                question: "You solved many problems but need hints in every graph mock. What changes next week?",
                answer: "Inspect two failed traces, identify modeling or visited-state errors, and replace two new-problem sessions with blank-file component and topological-order recalls. Track no-hint correctness and time spent debugging across the next two mocks. Extend the roadmap if fundamentals remain weak rather than treating day 90 as automatic readiness."
            },
            readiness: ["Produce a two-week calendar with review dates, one weekly mock, and a repair slot linked to a specific error.", "Explain and test at least one scan, traversal, and DP problem without hints, recording weak areas honestly."]
        },
        detailedContent: [
            {
                title: "Lesson 0: Build a Sustainable Weekly Cadence",
                content: `Why this matters: consistency beats irregular high-intensity bursts.
Learning Objective: design a weekly schedule that balances new learning and revision.
Core Theory: a balanced plan includes new problems, spaced review, and mock simulation.
Diagram (Mermaid):
flowchart LR
A["New pattern practice"] --> B["Revision loop"]
B --> C["Mock application"]
C --> A
Worked Example: four days new, two days revision, one day mock.
Common Mistakes: solving only new problems without recall practice.
Recap:
- consistency over intensity
- revision must be scheduled
- mocks convert knowledge to performance
Practice:
- draft your next four-week schedule`
            },
            {
                title: "Lesson 1: Spaced Repetition for Pattern Retention",
                content: `Why this matters: forgetting patterns is the biggest prep frustration.
Learning Objective: apply spaced intervals to solved problem revisits.
Core Theory: revisit solved problems at 3-day, 7-day, and 21-day intervals.
Worked Example: revision tracker with category tags and next-review date.
Common Mistakes: repeating only favorite problem types.
Recap:
- schedule revisits explicitly
- use category-balanced revision
- retrieval practice is more valuable than reread
Practice:
- tag your solved list and generate revisit dates`
            },
            {
                title: "Lesson 2: Pattern Rotation Strategy",
                content: `Why this matters: interviews mix categories unpredictably.
Learning Objective: rotate arrays, trees, graphs, and DP across the week.
Core Theory: interleaving improves transfer and reduces category-specific complacency.
Diagram (Mermaid):
flowchart TD
A["Array and string"] --> B["Tree and graph"]
B --> C["DP and greedy"]
C --> D["Mixed mock"]
Worked Example: weekly rotation map with difficulty ramp.
Common Mistakes: doing one category for weeks and losing breadth.
Recap:
- rotate categories intentionally
- include mixed sets before interviews
- ramp difficulty gradually
Practice:
- create a two-week interleaved plan`
            },
            {
                title: "Lesson 3: Mock Interview Operating Model",
                content: `Why this matters: realistic simulation reduces interview anxiety and variance.
Learning Objective: run mocks with objective scoring and targeted improvement loops.
Core Theory: evaluate understanding, approach quality, implementation accuracy, communication, and testing completeness.
Diagram (Mermaid):
flowchart LR
A["Mock round"] --> B["Rubric scoring"]
B --> C["Root-cause analysis"]
C --> D["Targeted drills"]
Worked Example: post-mock action list for the weakest two dimensions.
Common Mistakes: counting solved only and ignoring communication quality.
Recap:
- mocks should be measured
- feedback must map to actions
- one weak dimension can block offers
Practice:
- run one mock and fill a five-dimension rubric`
            },
            {
                title: "Lesson 4: Metrics That Actually Predict Readiness",
                content: `Why this matters: vanity metrics can hide real weaknesses.
Learning Objective: track meaningful metrics for progress decisions.
Core Theory: high-signal metrics include first-pass correctness, no-hint solve rate, and average debug recovery time.
Worked Example: weekly dashboard by pattern family.
Common Mistakes: tracking only total solved count.
Recap:
- quality metrics beat volume metrics
- trend by category reveals blind spots
- use data to pick next practice topics
Practice:
- define your weekly readiness dashboard`
            },
            {
                title: "Lesson 5: Final 14-Day Interview Taper Plan",
                content: `Why this matters: final weeks should optimize confidence, not introduce chaos.
Learning Objective: run a final preparation taper with mixed timed sets and targeted revision.
Core Theory: reduce new-topic load and increase timed mixed simulations.
Diagram (Mermaid):
flowchart LR
A["Target weak patterns"] --> B["Timed mixed sets"]
B --> C["Mock and review"]
Worked Example: two-week day-by-day taper structure.
Common Mistakes: starting many new hard topics just before interviews.
Recap:
- taper for stability and confidence
- mixed timed sets should dominate
- preserve sleep and consistency
Practice:
- craft your 14-day final plan`
            },
            {
                title: "Lesson 6: Course Recap and Capstone Checklist",
                content: `Why this matters: a final checklist reduces last-minute uncertainty.
Learning Objective: verify readiness across concepts, coding, and communication.
Core Theory: readiness requires balanced ability in arrays, trees, graphs, DP, and interview execution.
Recap:
- full-spectrum pattern coverage
- reliable dry run and complexity narration
- mock performance trends improving
Practice:
- complete one full mock loop and retrospective`
            }
        ]
    }
];

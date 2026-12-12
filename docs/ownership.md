# State ownership

The user selected one private runtime to own all states for each experiment run. Apply that choice independently to every method treatment. A replay treatment and a learned treatment share token fixtures and immutable weights where appropriate, but never mutable state storage.

The source and replay implementation follow this contract. CPU fault checks and bounded CUDA continuation and branch checks have passed. Learned corrections and training lifetimes remain unimplemented. This contract refines the [approved experiment-first architecture](architecture.md) and the [declaration sketch](../sketch/contracts.pyi). See [execution evidence](execution.md) for scope and limits.

## One owner, separate responsibilities

The private treatment runtime in `study.py` decides when complete states become live, accepted, replaced, or released. The treatment-scoped backend in `backend.py` performs storage operations and tracks allocations. The method adapter in `methods.py` selects the observation policy and predicts correction values or requests replay. It receives no state allocation, release, or query controls.

| Resource | Owner and lifetime |
| --- | --- |
| Original state and factual descriptors | Runtime. Retained from capture through treatment shutdown. The original state is the initial accepted state without a second allocation. |
| Borrowed base observation | Adapter may read it during proposal. It cannot mutate, retain, or release its tensors. Closing the adapter cannot invalidate them. |
| Returned correction values | Ownership transfers to the runtime on return. The adapter retains no mutable aliases. Runtime drops them after materialization or failure. These values are not a complete state. |
| Candidate state | Runtime. Backend allocates storage independent of original and accepted states. Candidate becomes accepted or is released. |
| Accepted state | Runtime. Remains live until a successful replacement or shutdown. The original anchor remains live after replacement. |
| Query branch | Runtime. Deep copy of the accepted state for one question. Released after the answer or error. |
| Replay teachers | Runtime in an evaluator-only scope. They cannot be borrowed by an inference adapter. Their overlap with runtime storage counts toward actual evaluation memory. |
| Partial backend allocations | Registered in the runtime's backend scope before fallible work. Failure before a handle returns must not leave them untracked. |
| Method parameters and unreturned predictor temporaries | Adapter. Its idempotent close releases its resources, never complete runtime states. |

The private runtime applies one lifetime policy to acceptance, rollback and cleanup. Method adapters use that policy through the existing private interface.

## Deletion transaction

The runtime first validates the request against the current accepted revision. A no-op keeps the same state and still charges admission work. Other requests follow this flow:

```mermaid
flowchart TD
    Prior[Keep prior and original live] --> Proposal[Adapter proposes from borrowed original]
    Proposal --> Candidate[Runtime materializes separate candidate]
    Candidate --> Check[Validate complete state and revision]
    Check --> Accepted[Adopt candidate and release superseded state]
    Check --> Rejected[Release candidate and keep prior]
```

The replay adapter requests the target revision. The runtime resolves retained original token IDs and invokes the backend. A learned adapter supplies correction values. The runtime injects them into fresh storage anchored to the original state. Each path uses the same candidate acceptance and cleanup rules.

The prior accepted state stays live until validation finishes. A rejected candidate, failed materialization, or rejected deployable score leaves it usable. Runtime fallback creates a new candidate after disposing of the failed one. Charge both attempts. Commit changes the accepted revision and state together. Releasing a superseded state must never release the original anchor through an alias.

If cleanup fails after adoption, the accepted revision remains the new revision. Stop the treatment and attempt teardown rather than claiming rollback or continuing with uncertain memory ownership. A cleanup failure before adoption also stops the treatment if disposal cannot be established. Retain the actual accepted revision and partial costs in its failure evidence.

Adapters cannot return a previous corrected state as the next anchor. A repeated deletion performs no proposal, injection, replay, or replacement. Independently ordered deletion runs receive independent runtime scopes.

## Questions and shutdown

A question checks the expected revision, forks the complete accepted state, runs the question and decoding, and releases its branch in a finally path. The branch owns all recurrent tensors, convolution buffers, cursors, and metadata. A question error preserves the accepted state. Later events proceed only under the declared failure policy and expected revision.

Treatment setup also has a cleanup scope. Failed capture or adapter preparation releases partial allocations and already initialized resources. Shutdown drops borrowed views and correction proposals, closes the adapter's own resources, and releases every tracked state. Adapter close failure must not prevent backend cleanup. Cleanup attempts all remaining resources; failures remain visible and never convert a failed treatment into success. Preserve the primary error when cleanup also fails.

Release and close are idempotent for an already released resource in the same scope. Using a released or foreign state fails. Python does not provide linear ownership or enforce readonly tensors here, so implementation checks remain necessary. Backend memory accounting distinguishes live tensors from memory reserved by an allocator. Dropping a handle does not prove that GPU work completed or device memory returned to the operating system.

Future training states need the same bounded lifetime discipline while preserving autograd until backward completes. The preparation sketch records this constraint without implementing a training runtime.

## Planned evidence

Before the learned experiment, exercise these paths through the private runtime and public study interface:

- Reject a malformed or nonfinite candidate. The previous revision still answers correctly, and candidate storage is no longer live.
- Accept two repairs. The second uses the original anchor, releases the first repaired state, and leaves the original intact.
- Repeat a deletion. Revision identity and accepted storage remain unchanged.
- Fail during candidate construction before a handle returns. Registered partial allocations are cleaned up.
- Fail while answering. The scratch branch is released, and a later independent question starts from the same accepted state.
- Fail during adapter closure. Backend cleanup still runs, and the error remains recorded.
- Fail while releasing a superseded state after adoption. The failure records the new accepted revision, stops the treatment, and attempts teardown.

Count original, prior, candidate, correction, scratch, and teacher storage while they overlap. Synchronize measurements under the declared numerical and timing policy. These are planned checks, not test results.

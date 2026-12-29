# High-quality Julia, from package design to a single access

**Prefer the smallest design that makes the important facts easy to find and hard to violate.** Count how many places must agree, how much a caller must remember, and how much work a change creates. Line count alone misses all three. A longer implementation can be more concise when it makes the algorithm visible and removes steps the reader would otherwise have to infer.

## A map for reading code

| Design goal | Signs it is working | Warning signs | Why it matters and when to reconsider |
| --- | --- | --- | --- |
| Correctness | Empty inputs, wrappers, and optimized methods preserve shape, result, and mutation rules. | An early exit changes the result type. A faster reduction silently reorders values. | Callers rely on one contract. A restricted algorithm can reject unsupported inputs explicitly. |
| Good abstractions | One operation hides a real decision. A new backend supplies a small fact or capability. | Callers unpack internals. Each backend copies validation. | The rule can change in one place. Keep a local branch when there is only one simple decision. |
| Minimal code | One source defines a policy. Defaults cover common cases. | Parallel tables, forwarding aliases, speculative options, or flags for internal steps. | Every independent choice adds maintenance work. A helper that removes repeated reasoning can justify extra lines. |
| Composability | Generic operations accept the capabilities they use and preserve the caller’s array family. | Concrete input restrictions or implicit conversion to a CPU array. | Other types can reuse the algorithm. Require a particular layout when the implementation truly depends on it. |
| Ownership | State lives with the resource or task it describes. Copies and views have clear lifetimes. | A view loses the owner’s state. A task changes another task’s default. | Mutation becomes predictable. A handle may still need its own independent state. |
| Data clarity | Names identify roles. Indices express positions. | A caller memorizes the order of several unrelated numbers or unwraps a cell for an ordinary result. | Readers can spot swaps and effects. Fixed shapes and driver output slots have genuine positional or storage semantics. |
| Readability | Caller, implementation, and error use the same terms. A local name explains a step. | Nested conditionals obscure cases. Comments narrate the edit. | A reader can reconstruct intent. A short conditional is fine when both outcomes are obvious. |
| Performance | Bulk operations keep data in place. Specialization is concentrated where types change the work. | Scalar host reads in a GPU loop, repeated invariant work, or every configuration compiled separately. | Consider transfers, allocation, and compilation alongside arithmetic. An explicit copy or temporary can reduce total work. |
| Maintainability | Optional dependencies and workarounds have clear boundaries and removal conditions. | Version branches spread into algorithms. Private fields become public commitments. | Future changes stay local. Keep a dependency in the core when most operations rely on it. |

**When goals compete**, preserve observable behavior and required resource limits first. Among correct designs, prefer the one that exposes fewer decisions to callers and keeps each invariant in fewer places. Accept extra machinery when it removes a real source of error or addresses a demonstrated cost. If the direct implementation already does that, leave it alone.

[Standalone instructions for a Julia coding agent](JULIA_GUIDELINES.md)

## How to read the evidence

The map and agent instructions are my synthesis for Julia 1.x. Julia documentation establishes language behavior and published conventions. Source links show project choices. I attribute PRs and reviews to [Tim Besard](https://github.com/maleadt) only where he authored the linked text. His comments address particular changes. The preferences about `NTuple` and `p[]` are ours.

The shared examples use [CUDA.jl 6.6.0](https://github.com/JuliaGPU/CUDA.jl/tree/fdf2249057daf2e54b0070088cece13435c164f8), [GPUArrays.jl 12.5.0](https://github.com/JuliaGPU/GPUArrays.jl/tree/5ae2007f271a4f283985fa1f07eb06f44eba7e1d), and [KernelAbstractions.jl 0.10.9](https://github.com/JuliaGPU/KernelAbstractions.jl/tree/a585449d8a1c9fbe6a062b179b361283b0dc21a1), including KernelInterface in the last repository. I also use [GPUArrays.jl 13.0.0](https://github.com/JuliaGPU/GPUArrays.jl/tree/12450dda8f8c671eb54e6b508db68240f772b218) for its newer sparse design. Later changes are identified separately. The papers explain the authors’ designs at the time of publication.

## 1. Where should a change land?

Consider a caller writing `f.(A)` for a `CuArray`. The operation is short because several decisions have distinct owners. Julia’s [broadcast interface](https://docs.julialang.org/en/v1/manual/interfaces/#man-interfaces-broadcasting) lets array types participate in the same expression.

| If the change concerns… | Look here first | What stays out of the caller |
| --- | --- | --- |
| The result’s storage | [CUDA.jl’s broadcast style and allocation](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/broadcast.jl#L5-L26) | How rank and memory kind determine the output array |
| Applying the expression | [GPUArrays’ broadcast implementation](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/broadcast.jl#L42-L81) | Checking axes, handling empty destinations, choosing linear or Cartesian indexing |
| Organizing the work | [KernelAbstractions’ setup](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/backend_launch.jl#L104-L135) and [launch](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/backend_launch.jl#L171-L211) | Deriving the workgroup geometry and checking device limits |
| Running on NVIDIA hardware | [CUDA.jl’s KernelInterface methods](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/CUDAKernels.jl#L121-L136) | Converting launch geometry to CUDA blocks and threads |

This separation has a practical limit. A new scalar formula usually belongs in `f`. A custom launch path would make the formula’s author responsible for decisions the packages already handle. Conversely, a rule about valid workgroup sizes belongs where all relevant launches can use it. Besard describes the cost of backend-specific validation drifting apart in [KernelAbstractions #800](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/800). The [shared validation](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/lib/KernelInterface/src/launch.jl#L170-L229) also makes errors more useful by identifying invalid combinations and reporting actual limits.

Two papers explain why the split works. In [*Effective Extensible Programming*, §§2 and 5.1.1](https://arxiv.org/pdf/1712.03112#page=7), Besard, Foket, and De Sutter show how a device backend can reuse the compiler and express address-space knowledge through a pointer type. In [*Rapid software prototyping for heterogeneous and distributed platforms*, §§4–5.1](https://users.elis.ugent.be/~brdsutte/research/publications/2019AESbesard.pdf#page=8), Besard and coauthors contrast the compatibility of scalar operations with the opportunity to execute an entire broadcast on the device. **Preserve the familiar operation while giving the implementation enough information to do it well.**

## 2. Which abstractions actually remove work?

**Ask the backend for the fact only it knows.** In [GPUArrays #811](https://github.com/JuliaGPU/GPUArrays.jl/pull/811), Besard moved alias detection behind `memory_location`. A backend can identify an allocation and byte offset. [GPUArrays](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/abstractarray.jl#L112-L180) owns the overlap rules and a conservative fallback. [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/array.jl#L138-L143) can supply the information without taking stream ownership through ordinary pointer conversion. The interface promises that asking about overlap has no side effects on a live array.

**Pass the concept intact.** In a [sparse-array review](https://github.com/JuliaGPU/GPUArrays.jl/pull/577#discussion_r1886346923), Besard questioned why callers had to split a matrix apart before passing it to a kernel. [GPUArrays #745](https://github.com/JuliaGPU/GPUArrays.jl/pull/745) later put common sparse formats in GPUArrays. Its [CSR type](https://github.com/JuliaGPU/GPUArrays.jl/blob/12450dda8f8c671eb54e6b508db68240f772b218/src/host/sparse/types.jl#L113-L139) keeps the buffers together while allowing their concrete types to vary. Its constructor checks metadata, while [the raw constructor contract](https://github.com/JuliaGPU/GPUArrays.jl/blob/12450dda8f8c671eb54e6b508db68240f772b218/src/host/sparse/types.jl#L18-L27) leaves structural properties of the data to the caller. A type earns its place when it groups values that must agree, supports meaningful operations, or controls construction. Document the guarantees it actually provides.

**Remove duplicate decisions before removing lines.** In [CUDA #3678](https://github.com/JuliaGPU/CUDA.jl/pull/3678), after 6.6.0, Besard described seven tables that had to agree on tensor-core operations. Some wrappers referred to nonexistent intrinsics. The change describes each supported combination once, derives sizes and counts, and defines the wrapper and its calling method together. That is a reason to generate code. For a few independent methods, writing them by hand is usually clearer. Julia’s [metaprogramming guidance](https://docs.julialang.org/en/v1/manual/metaprogramming/#Metaprogramming) favors keeping ordinary logic in functions.

**Keep the extension burden small.** Besard [questioned an extra backend alias](https://github.com/JuliaGPU/GPUArrays.jl/pull/576#discussion_r1907312347) and [asked whether a cache option exposed bookkeeping](https://github.com/JuliaGPU/GPUArrays.jl/pull/576#discussion_r1903829864). The same principle applies to dependencies. [GPUArrays #869](https://github.com/JuliaGPU/GPUArrays.jl/pull/869) moved Statistics methods into an [optional extension](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/Project.toml#L23-L29) and grouped [temporary workarounds](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/ext/StatisticsExt/workarounds.jl#L1-L16) by the upstream fix that will make them removable. An extension helps when users can meaningfully use the core without the dependency. See [Pkg’s extension model](https://pkgdocs.julialang.org/v1/creating-packages/#Behavior-of-extensions).

**Choose a function, branch, or method deliberately.** Use a local branch for a value-dependent choice. Name a function when the name explains a step or gives a rule one owner. Add a method when a different type supplies different behavior under the same contract. Prefer [Julia’s existing interfaces](https://docs.julialang.org/en/v1/manual/interfaces/#Interfaces) and keep methods [unambiguous](https://docs.julialang.org/en/v1/manual/methods/#man-method-design-ambiguities). Avoid extending someone else’s function for someone else’s types without coordination. That can change unrelated callers through [type piracy](https://docs.julialang.org/en/v1/manual/style-guide/#avoid-type-piracy).

## 3. What must stay true across methods?

**A familiar name brings a familiar contract.** [GPUArrays #885](https://github.com/JuliaGPU/GPUArrays.jl/pull/885) records why broadcasting differently shaped inputs can pair the wrong elements for `map`. The [resulting methods](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/broadcast.jl#L89-L125) reuse broadcast for equal sizes and handle other shapes according to joint iteration and shape rules. [PR #842](https://github.com/JuliaGPU/GPUArrays.jl/pull/842) fixes a smaller but equally observable mistake. An empty `map!` must still return its destination. Treat early exits, dimension errors, output types, and aliasing as part of the operation.

**State belongs at the level where its meaning is true.** A cache may own an allocation even when it does not own a particular handle to it. In [GPUArrays #863](https://github.com/JuliaGPU/GPUArrays.jl/pull/863), copies of a handle lost the information needed to tell whether their storage could be reused. The solution distinguishes the [handle’s release responsibility](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/abstractarray.jl#L59-L99) from [ownership of the shared allocation](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/alloc_cache.jl#L33-L66). [CUDA #3614](https://github.com/JuliaGPU/CUDA.jl/pull/3614) uses the latter to [reject graph capture](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/array.jl#L534-L540) when replay could touch recycled storage. Two flags express two facts. Merging them because they look alike recreates the bug.

**Scope is part of an effect.** [KernelAbstractions #910](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/910) limits KernelInterface’s `device!` to the calling task. [CUDA #3431](https://github.com/JuliaGPU/CUDA.jl/pull/3431) implements this by [switching the context](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/CUDAKernels.jl#L96-L107) without changing the default for future tasks. The similarly named native CUDA operation has broader effects. The [interface contract](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/lib/KernelInterface/src/host.jl#L158-L182) also distinguishes changing devices from synchronization. Julia’s [`!` convention](https://docs.julialang.org/en/v1/manual/style-guide/#bang-convention) signals mutation. Document which object or task changes, what aliases can observe, and whether a call waits for queued work.

## 4. What does the reader have to remember?

Three different questions can hide behind similar Julia syntax.

| Expression | What to look for | Preferred decision |
| --- | --- | --- |
| `NTuple{N,T}` | Does the length carry meaning? Are the entries variations of one thing or independent roles? | Default to names for domain data. Keep a fixed tuple for a real shape, coordinate, or layout requirement. |
| `p[1]` | Does the algorithm mean the first position, or must the reader recall what slot one stands for? | Ordinary indexing is fine. Give a distinct role a name where the value is created or unpacked. |
| `p[]` | What does zero-argument indexing do for this particular object? Why is the caller handling storage? | Prefer a direct result or named operation in application code. Retain deliberate reference or single-element semantics at the boundary that needs them. |

**Choose names that travel with the data.** A local binding or destructuring can explain a short-lived pair. Use [keywords](https://docs.julialang.org/en/v1/manual/functions/#Keyword-Arguments) for choices that are easy to swap at a call site. Use positional types to [select methods](https://docs.julialang.org/en/v1/manual/methods/#Note-on-Optional-and-keyword-Arguments). A [named tuple](https://docs.julialang.org/en/v1/manual/types/#Named-Tuple-Types) makes a small returned record self-describing. A [constructor](https://docs.julialang.org/en/v1/manual/constructors/#man-inner-constructor-methods) can enforce a relationship among fields. Naming the fields inside a function alone cannot prevent a caller from supplying two positional arguments in reverse order.

In [*Flexible Performant GEMM Kernels on GPUs*, pp. 4–5](https://arxiv.org/pdf/2009.12263#page=5), Faingnaert, Besard, and De Sutter name tile dimensions so that a matrix axis retains its identity through projection. [CUDA’s block-copy layout](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/array.jl#L874-L925) uses positional triples locally, immediately unpacks them, then returns named dimensions and pitches. The more widely a value travels, the more useful its names become. Besard [suggested fixed tuples and ordinary indexing](https://github.com/JuliaGPU/CUDA.jl/pull/3052#discussion_r3094153771) for a bounded sequence of dimensions. Here the positions themselves specify the order being manipulated.

**Type annotations can exclude real inputs.** Julia defines [`NTuple{N,T}`](https://docs.julialang.org/en/v1/manual/types/#Vararg-Tuple-Types) using `Vararg`. In [KernelAbstractions #1023](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/1023), Besard traced a later PoCL constructor fix to `NTuple{N,<:Integer}`. That signature inadvertently required dimensions to share one integer type. [The 0.10.10 implementation](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/3e05cf0703aa641e68c85efe0a40fbe8807765c4/src/pocl/device/array.jl#L31-L41) accepts mixed integer types with `NTuple{N,Integer}` and converts them at construction. Specify homogeneity only when the operation requires it.

**Ask why the caller needs a cell.** If a function creates a `Ref` solely to hand back one result, callers inherit an extra object and must know when its value is ready. Return the value directly. If the identity of a shared cell matters, a plain value would lose that behavior.

**The cost of `p[]` depends on the receiver.** Julia documents both [dereferencing a `Ref`](https://docs.julialang.org/en/v1/base/c/#Core.Ref) and [extracting the sole element of an array](https://docs.julialang.org/en/v1/manual/arrays/#Omitted-and-extra-indices). A [CUDA driver query](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/lib/cudadrv/execution.jl#L370-L374) uses a local output slot and returns its value. [GPUArrays’ `DataRef`](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/abstractarray.jl#L75-L80) checks that the handle is live. Reading [CUDA’s `CuRefValue`](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/refpointer.jl#L84-L95) synchronizes and copies to the host. A cosmetic rewrite to [`getindex(p)`](https://docs.julialang.org/en/v1/manual/functions/#Operators-With-Special-Names) changes none of these effects. Also distinguish [`T[]` for an empty typed vector](https://docs.julialang.org/en/v1/manual/arrays/#man-array-typed-literal) from reading a value.

## 5. What makes a small expression readable?

- **Name the same thing the same way.** In [CUDA #2733](https://github.com/JuliaGPU/CUDA.jl/pull/2733#discussion_r2050316840), Besard asked why a single argument changed from `is_nnz` to `ptr` between caller and callee. If its meaning changes during preprocessing, name the transition. Use a short intermediate value or an `if` when the reader otherwise has to decode several interacting conditions. Besard framed this as a [personal preference in a solver review](https://github.com/JuliaGPU/CUDA.jl/pull/2763#discussion_r2062695272).
- **Expose the operation a caller can rely on.** Prefer [documented accessors](https://docs.julialang.org/en/v1/manual/style-guide/#Prefer-exported-methods-over-direct-field-access) over private fields. A field is appropriate when it is explicitly part of the API. Besard [distinguishes fields from public behavior](https://github.com/JuliaGPU/GPUArrays.jl/pull/647#discussion_r2521739209) and [questions mechanical underscore prefixes](https://github.com/JuliaGPU/GPUArrays.jl/pull/717#discussion_r3166055261). Follow local naming conventions. Julia’s [`public` and `export`](https://docs.julialang.org/en/v1/manual/modules/#Export-lists) have different effects on names brought in by `using`. The `public` keyword requires Julia 1.11 or later.
- **Explain the constraint that survives the edit.** In [CUDA #3161](https://github.com/JuliaGPU/CUDA.jl/pull/3161#discussion_r3361152210), Besard asked to remove commentary about the previous implementation. The [resulting comment](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/compiler/execution.jl#L956-L962) explains why launching a kernel needs a separate random stream. That tells the next maintainer what would break if they simplified it. A tracked upstream fix is worth retaining when it specifies exactly when to delete a workaround.

### When more lines make the code more concise

**Count the steps a reader has to reconstruct.** Suppose you are implementing the inner loop of a matrix multiplication. For each `k`, multiply column `k` of `A` by row `k` of `B` and add the result to the running total. You can run the following blocks in order in a Julia session.

The shorter version stores the four output entries in a vector, one column after the other.

```julia
A = [2 3; 3 4]
B = [1 2; 5 6]

flat = zeros(Int, 4)
for k in axes(A, 2), q in eachindex(flat)
    flat[q] = muladd(A[mod1(q, 2), k], B[k, fld1(q, 2)], flat[q])
end
```

Which products contribute to `flat[3]`? First you have to work out that `mod1(3, 2)` gives row 1 and `fld1(3, 2)` gives column 2. The indexing arithmetic hides the multiplication.

**Let the shape carry the indexing rule.** Give the result its natural matrix shape. Name the two inputs to each update and make the destination explicit.

```julia
function add_outer_product!(acc, a, b)
    for j in eachindex(b), i in eachindex(a)
        acc[i, j] = muladd(a[i], b[j], acc[i, j])
    end
end

acc = zeros(Int, 2, 2)
for k in axes(A, 2)
    a = @view A[:, k]
    b = @view B[k, :]
    add_outer_product!(acc, a, b)
end

@assert reshape(flat, 2, 2) == acc == A * B == [17 22; 23 30]
```

Now you can read `acc[1, 2]` straight from row 1 of `A` and column 2 of `B`. The two updates add `2 × 2` and `3 × 6`, giving 22. The longer version removes a calculation the reader had to perform to understand every access.

**Follow the storage back to its owner.** The caller creates `acc` once and keeps it across iterations. The `!` helper updates that same matrix, so the caller can ignore its return value. Each `@view` shares storage with its source. If an algorithm needs a separate, reusable buffer, `@views dest .= A[:, k]` copies the values into it without first creating a temporary column.

For ordinary matrix multiplication, `A * B` already expresses the operation. This example illustrates the indexing choices inside an implementation. The assertion checks this example’s result. A speed comparison would require measuring both versions on the target hardware.

## 6. Which costs justify extra code?

**Distinguish argument types from field types.** [Generic arguments](https://docs.julialang.org/en/v1/manual/style-guide/#Avoid-writing-overly-specific-types) let the same algorithm accept views and custom arrays. A method can accept `AbstractVector` while a containing struct stores `data::A` with `A<:AbstractVector`. In repeatedly accessed data, [concrete field types](https://docs.julialang.org/en/v1/manual/performance-tips/#Avoid-fields-with-abstract-type) can help inference. CUDA’s [`CompiledKernel{K,F}`](https://github.com/JuliaGPU/CUDA.jl/blob/fdf2249057daf2e54b0070088cece13435c164f8/CUDACore/src/CUDAKernels.jl#L111-L124) preserves the types of both the compiled kernel and the original callable. The latter keeps captured data available at launch. Keep ordinary runtime values out of type parameters unless the generated work genuinely depends on them.

**Specialize only the work that benefits.** CUDA [requires calls in device code to resolve at compilation](https://cuda.juliagpu.org/stable/development/kernel/#Kernel-compilation-requirements). On the host, Besard’s [KernelAbstractions #900](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/900) moved argument-independent work into [`launch_setup`](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/backend_launch.jl#L126-L141) and [`launch_geometry`](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/backend_launch.jl#L307-L326) so each new kernel needs less compilation. Preserve information where the compiler needs it, and avoid making unrelated code depend on it. Julia’s manual describes [specialization heuristics](https://docs.julialang.org/en/v1/manual/performance-tips/#Be-aware-of-when-Julia-avoids-specializing) and [function barriers](https://docs.julialang.org/en/v1/manual/performance-tips/#kernel-functions).

**Choose the iteration semantics first.** For scalar-friendly arrays, iterate values directly, use `eachindex` for valid traversal indices, and use `axes` for dimensional structure. On GPU arrays, a [host scalar loop](https://cuda.juliagpu.org/stable/usage/workflow/#UsageWorkflowScalar) can move one element at a time. An index inside a device kernel is ordinary work. Prefer bulk operations when they preserve the intended pairing and shape. Consider [reusing a destination](https://docs.julialang.org/en/v1/manual/performance-tips/#Pre-allocate-outputs) when overwriting it is allowed and aliasing is understood. A fused broadcast can avoid intermediates, while [materializing an invariant](https://docs.julialang.org/en/v1/manual/performance-tips/#man-performance-unfuse) can avoid recomputing it across a larger axis. See [Julia’s array iteration guidance](https://docs.julialang.org/en/v1/manual/arrays/#Iteration).

**Keep each optimization close to the conditions that justify it.** [GPUArrays’ `map!`](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/broadcast.jl#L116-L135) computes a common length, accounts for each first index, and leaves the callback outside the unchecked access. [`@inbounds`](https://docs.julialang.org/en/v1/devdocs/boundscheck/#Eliding-bounds-checks) is justified only by valid indices. KernelAbstractions’ [`@Const`](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/KernelAbstractions.jl#L153-L170) promises both read-only use and absence of aliasing. Its [workgroup barrier](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/KernelAbstractions.jl#L299-L310) requires every work-item to reach it. Extracting a helper or adding an early return can change those guarantees.

**Preserve the mathematics.** [GPUArrays #822](https://github.com/JuliaGPU/GPUArrays.jl/pull/822) allows reordering only for [recognized operations on appropriate element types](https://github.com/JuliaGPU/GPUArrays.jl/blob/5ae2007f271a4f283985fa1f07eb06f44eba7e1d/src/host/mapreduce.jl#L14-L45). Multiplication of matrices and multiplication of ordinary scalars have different order requirements. Preserving order still leaves the separate question of grouping and floating-point rounding. In [CUDA #3633](https://github.com/JuliaGPU/CUDA.jl/pull/3633), Besard retired a vendor norm path for affected types because it mishandled very small values. The most specialized method can be the one to remove.

**Prefer simpler code when the benefit is unclear.** In [GPUArrays #717](https://github.com/JuliaGPU/GPUArrays.jl/pull/717#discussion_r3240382213), Besard chose simpler code after finding no meaningful performance difference. In [KernelAbstractions #941](https://github.com/JuliaGPU/KernelAbstractions.jl/pull/941#discussion_r4465728407), he kept specialized arithmetic after examining the generated code and [grouped it with its assumptions](https://github.com/JuliaGPU/KernelAbstractions.jl/blob/a585449d8a1c9fbe6a062b179b361283b0dc21a1/src/nditeration.jl#L258-L278). Both choices follow the same principle. Introduce complexity only for a specific benefit, keep it local, and leave enough explanation for someone to remove it when conditions change.



JULIA GUIDELINES
# Writing and changing Julia code

Choose the simplest design that preserves the behavior callers rely on. **Judge concision by how much the reader must reconstruct.** Three clear statements can be more concise than one nested expression. Count the indexing rules, hidden effects, and intermediate representations a reader must track, as well as the places that must change together.

## Design

- **Start at the call site.** Read existing callers. Preserve result types, shapes, errors, and edge cases unless the task explicitly changes them. State preconditions and check shared assumptions once, before relying on them.
- **Give each rule one home.** Share logic that must stay consistent. Introduce an abstraction when it names a useful concept, protects an invariant, or hides a decision callers would otherwise repeat. Avoid speculative options and wrappers.
- **Let the data shape express the algorithm.** Use `acc[i, j]` when the math works on rows and columns. Keep a plain tuple for a small, fixed result whose positions are clear or immediately unpacked into names. Avoid converting between buffers and tuples just to satisfy a helper you control. Use existing Julia interfaces when their semantics fit.
- **Write the common algorithm once.** Use multiple dispatch for type-dependent behavior. Accept a function when the caller chooses an operation. Keep simple value-dependent choices local.

## Implementation

- **Make ownership clear.** Allocate reusable workspace once in the caller that knows its lifetime. Pass it to `!` helpers that update it in place. Make sharing and mutation visible. An internal helper can return `nothing` when the caller only needs the effect. Preserve return values that callers rely on.
- **Express slices directly.** Use `:` for a whole dimension and ranges for subsets. For a `Matrix`, `A[:, j]` copies a column and `@view A[:, j]` shares its storage. Use `@views dest .= A[rows, j]` to copy values into an existing destination without first materializing the source slice. Check whether the arrays overlap.
- **Prefer dot syntax for elementwise work.** Write scalar logic once and broadcast it at the call site with `f.(x)`. Use `.=` when reusing the destination is safe and intended. Keep matrix products, reductions, and order-dependent steps explicit. Prefer a plain `for` loop when it makes traversal order or repeated updates easier to see.
- **Prefer ordinary functions and dispatch.** Use advanced metaprogramming techniques only when they simplify the overall design or meet a requirement simpler code cannot. Write small, hygienic macros to transform syntax. Reserve `@generated` functions for building code from argument types and keep the generator pure.
- **Write for the next reader.** Follow Julia, project, and domain naming conventions where they fit. Otherwise, name values by role and functions by purpose. Readers should understand what a call returns or changes without reading the implementation. Name intermediate results when they clarify the algorithm. Comment on constraints and tradeoffs that the code cannot convey.

## Performance

- **Keep implementations generic.** Constrain arguments only as the contract or dispatch requires. Derive intermediate types and storage from inputs and operations. Choose precision and storage location deliberately. Preserve concrete field types in hot paths and separate setup from specialized code.
- **Optimize where the cost is clear.** Consider compilation, allocation, repeated work, and data movement. Keep optimizations local and preserve numerical, aliasing, and synchronization guarantees. Verify results and benchmark the complete operation on the target backend before claiming a speedup. If the direct implementation already meets the requirements, leave it alone.

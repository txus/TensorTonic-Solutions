# Online Softmax

A long row may be too large to keep on the GPU in one tile. One program can process it in chunks, keeping just a running maximum $m$ and a denominator $l$ between chunks. Once the program has seen every value, it reads the row again to write the probabilities. The word **online** refers to how the statistics are updated as new values arrive.

## One probability per column

For an $(M, N)$ input matrix $x$, the kernel writes

$$
\texttt{out}[i, j] = \frac{\exp(x[i, j] - m_i)}{l_i}, \quad m_i = \max_k x[i, k], \quad l_i = \sum_k \exp(x[i, k] - m_i)
$$

Here $M$ is the row count and $N$ is the number of columns. The maximum $m_i$ keeps each exponent nonpositive. The denominator $l_i$ is the sum of all the resulting weights in row $i$. Subtracting the same maximum from every entry multiplies all weights by a common factor, which cancels during division.

## How a new maximum changes earlier weights

Take the row $[0,1]$ and process one value at a time. After seeing only zero, its weight is $e^{0-0}=1$. Seeing the second value raises the maximum to one. The first value now has weight $e^{-1}$ and the new value has weight one.

| Values seen | Maximum | Weights at that maximum | Sum |
| --- | --- | --- | --- |
| 0 | 0 | 1 | 1 |
| 0 and 1 | 1 | 0.3679 and 1 | 1.3679 |

Saving each weight when it first appears would give two ones. Their sum is 2, even though the final denominator is about 1.3679. Dividing those saved weights by 1.3679 would make the probabilities sum to more than one. The correct pair is about 0.2689 and 0.7311.

For a longer row, let $m$ be the maximum of all entries seen so far and $l$ their weight sum at that maximum. Let $c$ be the set of column indices in the next chunk. The following equations describe one update within a row.

$$
m_\text{local} = \max_{j \in c} x_j, \quad m_\text{new} = \max(m, m_\text{local})
$$

$$
l_\text{new} = l \cdot \exp(m - m_\text{new}) + \sum_{j \in c} \exp(x_j - m_\text{new})
$$

The earlier weights all change by the same factor. For any earlier entry $x_j$,

$$
\exp(x_j-m)\exp(m-m_{\text{new}})=\exp(x_j-m_{\text{new}}).
$$

That common factor can multiply the entire previous sum once. The incoming weights already use the new maximum. Multiplying them by the factor again would make their contribution too small whenever the maximum increases. If the maximum stays the same, the factor is one.

## Why the row needs a second pass

Each program owns one row. The first pass carries only the running maximum and sum between chunks. After the final chunk, these two numbers describe the scale and total weight of the whole row. They cannot recover the individual inputs. For example, reversing a row preserves the maximum and sum but reverses the order of the output probabilities.

Reading the row again lets every position use the same final maximum and denominator. Different programs can finish their rows in any order because the statistics for one row never depend on another.

## What happens in the last chunk

The starter uses chunks of 1,024 values. A row of length 1,025 has one full chunk and a final chunk containing one value. That single value could be the largest entry in the entire row. It has to participate in both the maximum and the weight sum.

For a row of three values and a chunk of four lanes, one lane is padding. It must leave the maximum unchanged and contribute zero to the denominator. Negative infinity has both properties for finite inputs. After subtracting the maximum, its exponential is zero. In the second pass, the store mask keeps the extra lane from writing into the next row.

## The cost of rereading a row

This kernel reads each input element twice and writes each output once. A float32 value takes four bytes, so a row of $N$ values requires $12N$ bytes of logical memory traffic. A row of 1,024 values accounts for 12 KiB. Cache hits can reduce how many bytes reach device memory.

The second read may find data in cache, depending on how many rows are active and what other work runs alongside them. A cache hit still requires a read. The reductions and exponentials also take time, so a byte count alone cannot predict runtime.

Processing a fixed number of elements at a time keeps the working set bounded as the row grows. A wider chunk reduces the number of updates to the running statistics, but may use more registers. The best choice depends on the device and row length.

## Choosing the initial statistics

**Choosing the initial state.** Before the first chunk, the denominator is zero and the maximum is $-\infty$. Every finite input exceeds that maximum. The first chunk therefore sets the scale, and later chunks can change it.

For a concrete scale check, consider 1,024 zeros followed by $\ln(1024)$. The first chunk has total weight 1,024. The last entry raises the maximum, shrinking each earlier weight to $1/1024$. Together they now weigh one, exactly as much as the final entry. Its probability is therefore $1/2$, and each earlier probability is $1/2048$.

## When a single tile is enough

A streaming implementation that finds the maximum first, sums exponentials next and writes probabilities last needs three reads per element if it cannot retain the row. Combining the first two steps saves one read per element.

When the whole row fits in a single tile, a fused softmax can load each value once and keep it available through normalization. This avoids the second read, but the storage needed for the tile grows with the row width.

For attention, the next operation is a weighted sum. Keeping a running weighted sum alongside the denominator removes the need to produce individual probabilities. This is the connection to the next exercise, FlashAttention.

When the maximum increases during attention, the earlier weighted sum needs the same rescaling as the denominator. Otherwise the earlier values retain too much influence.

## Two chunks with different peaks

For $x=[1,2,0.5,1.5]$, use chunks of width two. The two chunks are $[1,2]$ and $[0.5,1.5]$.

**First chunk.** The maximum is 2. The first two weights sum to $e^{-1}+1\approx1.368$.

**Second chunk.** Its largest value is 1.5, so the maximum stays at 2. Adding $e^{-1.5}+e^{-0.5}$ brings the running sum to about 2.198.

**Second pass.** For each value, subtract the final maximum of $2$, exponentiate and divide by the denominator of approximately $2.198$. The output is approximately $[0.1674, 0.4551, 0.1015, 0.2760]$. The four entries sum to one up to rounding.

If chunk $1$ had instead been $[3.0, 0.0]$, the running max would have jumped to $3.0$ and the rescale factor would be $\exp(2.0 - 3.0) \approx 0.368$. The old $l = 1.368$ becomes $1.368 \cdot 0.368 \approx 0.503$ before the new chunk's exponentials $\exp(0) + \exp(-3) \approx 1.050$ are added in, yielding $l \approx 1.553$. That single rescale of the prior partial sum is the entire correctness argument for the recurrence.

## Common mistakes

* **Including padding in the denominator.** A finite placeholder can tie a real logit. Every tied lane adds $e^0=1$, so even a masked output store cannot repair the denominator.
* **Rescaling the entire updated sum.** Only the old contribution needs to change scale. In the two-value example, the incoming weight must remain one.
* **Starting the maximum at zero.** For a row of very negative numbers, subtracting zero can make every exponential underflow. Subtracting the true maximum keeps at least one exponential equal to one.
* **Saving probabilities too soon.** A later chunk can change the denominator even when the maximum stays fixed. The first two weights in the four-value example stay unchanged, but their share of the total falls as more values arrive.
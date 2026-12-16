# InterpBench inventory, complete (run on the Mac)

This completes `interpbench-inventory.md`, which the cloud sandbox could read only partway. All data comes from Hugging Face revision `a1242a84f8a4d07d1be9a8f5ec710415198016b2` of `cybershiptrooper/InterpBench`, together with the case sources in the InterpBench code repository (FlyingPumba/InterpBench, commit `220791e`).

- **Source inventory:** `atlas/computejepa/inventory_from_source.py`, from the cloud branch, unchanged.
- **Compilation:** `atlas/interpbench/compile_check.py` compiles each case's RASP program with Tracr and reads the full computation graph, including the inside of library helpers.
- **Raw rows:** `interpbench-inventory-full.json`.

## Summary

- **86 cases.**
  - 84 are Tracr programs and 2 are IOI (GPT-2-shaped, not Tracr).
  - All 84 Tracr cases ship trained (SIIT) weights on Hugging Face. The two IOI weight files were not downloaded.
- **Compiled Tracr weights are not shipped, but all 84 programs compile** with the pinned Tracr fork, in 4–8 s each on one CPU thread. Every case therefore has both a compiled transformer (the exact program) and a trained one (the SIIT model).
- **56 of the 84 are single-position lookups.** Their graph has no Select, so no information moves between positions; most are one Map from token to token. 11 cases are flagged `is_trivial` by InterpBench.
- **28 are relational.** They use Select, so they move information between positions.
  - 21 of them have 3 or more primitive stages in sequence; that's what "Stages" counts, the longest chain of RASP operations.
  - The deepest is case 113 (invert if sorted, 10 stages, 650k parameters).

## Training cost measured here

Trained-model training uses InterpBench's own command with the published settings and early stopping, on one CPU thread while other jobs shared the machine.

| Case | Model | Epochs to early stop | Time |
|---|---|---|---|
| 3 (fraction of 'x' so far) | 3,456 parameters | 3 | 5 min 22 s |
| 52 (square root, a typical lookup) | 384 parameters | 60 | 93 min |

Time is set by how many epochs a case needs, not by model size: a 9× smaller model took 17× longer. Training all 86 cases is therefore days of single-thread CPU time, not hours. The compiled Tracr versions take seconds each.

## Which cases to use for transfer

Lookups have nothing relational to transfer, so they work only as negative controls. For transfer, I'd pick relational cases that come in families sharing a primitive but computing different things:

| Family | Cases | Why |
|---|---|---|
| Counting by token identity | 7 (histogram), 18 (frequency class), 25 (normalized frequency), 14 (count of 'a') | Same Select → SelectorWidth core, then different maps (2–3 stages). This is the current pilot pair, 7 and 18. |
| Counting by comparison | 63 (number of smaller elements), 44 (number of larger elements) | The same graph with the comparison flipped: a minimal pair. |
| Length-based arithmetic | 67 (multiply by length), 71 (divide by length) | Shared SelectorWidth length, opposite maps. |
| Prefix aggregation | 3, 39 (fraction of 'x' so far, widths 12 and 120), 4 (open minus close fraction) | Numeric Aggregate. 3 and 39 are the same program at two scales. |
| Positional rearrangement | 2 (reverse, 6 stages), 93 and 103 (swap neighbours, 5), 58 (mirror, 5), 110 (insert zeros, 3), 111 (last element, 6) | Multi-stage index arithmetic feeding an Aggregate. This is the hardest structured family. |
| Halves | 45 (double the first half), 82 (halve the second half) | Shared length and index comparison, different maps. |

Hold out a whole family to test transfer of structure rather than of a single program. Positional rearrangement is the natural held-out family: it is multi-stage, and it shares only low-level primitives (SelectorWidth, index maps) with the counting families.

## Tables

### Relational (28)

| Case | Task | Kind | Stages | Primitives in compiled graph | Layers | Width | Parameters (trained) | Trained weights on HF | Compiles with Tracr |
|---|---|---|---|---|---|---|---|---|---|
| 113 | Inverts the sequence if it is sorted in ascending order, otherwise leaves it unchanged. | relational | 10 | 4 Select, 2 Aggregate, 2 SelectorWidth, 7 Map | 7 | 88 | 650,496 | yes | yes |
| 111 | Returns the last element of the sequence and pads the rest with zeros. | relational | 6 | 2 Select, 1 Aggregate, 1 SelectorWidth, 2 Map | 3 | 24 | 20,736 | yes | yes |
| 21 | Extract unique tokens from a string | relational | 6 | 2 Select, 1 Aggregate, 1 SelectorWidth, 2 Map | 4 | 50 | 118,400 | yes | yes |
| 2 | Reverse the input sequence. | relational | 6 | 2 Select, 1 Aggregate, 1 SelectorWidth, 2 Map | 4 | 56 | 150,528 | yes | yes |
| 97 | Scale a sequence by its maximum element. | relational | 6 | 3 Select, 1 Aggregate, 2 SelectorWidth, 2 Map | 3 | 200 | 1,440,000 | yes | yes |
| 93 | Swaps the nth with the n+1th element if n%2==1. | relational | 5 | 2 Select, 1 Aggregate, 1 SelectorWidth, 1 Map | 3 | 20 | 14,400 | yes | yes |
| 103 | Swap consecutive numbers in a list | relational | 5 | 2 Select, 1 Aggregate, 1 SelectorWidth, 1 Map | 3 | 24 | 20,736 | yes | yes |
| 124 | Check if all elements in a list are equal. | relational | 5 | 2 Select, 2 SelectorWidth, 2 Map | 3 | 24 | 20,736 | yes | yes |
| 82 | Halve the elements in the second half of the sequence. | relational | 5 | 1 Select, 1 SelectorWidth, 3 Map | 4 | 24 | 27,648 | yes | yes |
| 58 | Mirrors the first half of the sequence to the second half. | relational | 5 | 2 Select, 1 Aggregate, 1 SelectorWidth, 1 Map | 3 | 32 | 36,864 | yes | yes |
| 129 | Checks if all elements are a multiple of n (set the default at 2). | relational | 4 | 1 Select, 1 SelectorWidth, 3 Map | 3 | 4 | 576 | yes | yes |
| 45 | Doubles the first half of the sequence | relational | 4 | 1 Select, 1 SelectorWidth, 2 Map | 3 | 24 | 20,736 | yes | yes |
| 11 | Counts the number of words in a sequence based on their length. | relational | 3 | 1 Select, 1 Aggregate, 1 Map | 2 | 12 | 3,456 | yes | yes |
| 4 | Return fraction of previous open tokens minus the fraction of close tokens. | relational | 3 | 2 Select, 2 Aggregate, 3 Map | 2 | 20 | 9,600 | yes | yes |
| 13 | Analyzes the trend (increasing, decreasing, constant) of numeric tokens. | relational | 3 | 1 Select, 1 Aggregate, 1 Map | 2 | 20 | 9,600 | yes | yes |
| 110 | Inserts zeros between each element, removing the latter half of the list. | relational | 3 | 1 Select, 1 Aggregate, 1 Map | 2 | 20 | 9,600 | yes | yes |
| 67 | Multiply each element of the sequence by the length of the sequence. | relational | 3 | 1 Select, 1 SelectorWidth, 1 Map | 2 | 24 | 13,824 | yes | yes |
| 71 | Divide each element by the length of the sequence | relational | 3 | 1 Select, 1 SelectorWidth, 1 Map | 2 | 24 | 13,824 | yes | yes |
| 18 | Classify each token based on its frequency as 'rare', 'common', or 'frequent'. | relational | 3 | 2 Select, 2 SelectorWidth, 1 Map | 2 | 26 | 15,808 | yes | yes |
| 19 | Removes consecutive duplicate tokens from a sequence. | relational | 3 | 1 Select, 1 Aggregate, 1 Map | 2 | 32 | 24,576 | yes | yes |
| 25 | Normalizes token frequencies in a sequence to a range between 0 and 1. | relational | 3 | 2 Select, 2 SelectorWidth, 1 Map | 2 | 62 | 91,264 | yes | yes |
| 14 | Returns the count of 'a' in the input sequence. | relational | 2 | 1 Select, 1 SelectorWidth | 2 | 8 | 1,536 | yes | yes |
| 3 | Returns the fraction of 'x' in the input up to the i-th position for all i. | relational | 2 | 1 Select, 1 Aggregate, 1 Map | 2 | 12 | 3,456 | yes | yes |
| 7 | Returns the number of times each token occurs in the input. | relational | 2 | 1 Select, 1 SelectorWidth | 2 | 17 | 6,800 | yes | yes |
| 44 | Replaces each element with the number of elements greater than it in the sequence | relational | 2 | 1 Select, 1 SelectorWidth | 2 | 24 | 13,824 | yes | yes |
| 63 | Replaces each element with the number of elements less than it in the sequence. | relational | 2 | 1 Select, 1 SelectorWidth | 2 | 24 | 13,824 | yes | yes |
| 24 | Identifies the first occurrence of each token in a sequence. | relational | 2 | 1 Select, 1 Aggregate | 2 | 36 | 31,104 | yes | yes |
| 39 | Returns the fraction of 'x' in the input up to the i-th position for all i. | relational | 2 | 1 Select, 1 Aggregate, 1 Map | 2 | 120 | 345,600 | yes | yes |

### Single-position lookups (56)

| Case | Task | Kind | Stages | Primitives in compiled graph | Layers | Width | Parameters (trained) | Trained weights on HF | Compiles with Tracr |
|---|---|---|---|---|---|---|---|---|---|
| 15 | Returns each token multiplied by two and subtracted by its index. | lookup | 3 | 3 Map | 3 | 4 | 576 | yes | yes |
| 130 | Clips each element to be within a range (make the default range [2, 7]). | lookup | 3 | 4 Map | 3 | 4 | 576 | yes | yes |
| 40 | Sum the last and previous to last digits of a number | lookup | 2 | 3 Map | 2 | 4 | 384 | yes | yes |
| 53 | Increment elements at odd indices by 1 | lookup | 2 | 2 Map | 2 | 4 | 384 | yes | yes |
| 56 | Sets every third element to zero. | lookup | 2 | 2 Map | 2 | 4 | 384 | yes | yes |
| 8 | Identity | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 30 | Tags numeric tokens in a sequence based on whether they fall within a given range. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 31 | Identify if tokens in the sequence are anagrams of the word 'listen'. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 33 | Checks if each token's length is odd or even. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 41 | Make each element of the input sequence absolute | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 43 | Returns the corresponding Fibonacci number for each element in the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 46 | Decrements each element in the sequence by 1 | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 49 | Decrements each element in the sequence until it becomes a multiple of 3. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 50 | Applies the hyperbolic cosine to each element | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 51 | Checks if each element is a Fibonacci number | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 52 | Takes the square root of each element. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 54 | Applies the hyperbolic tangent to each element. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 55 | Applies the hyperbolic sine to each element. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 60 | Increment each element in the sequence by 1. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 62 | Replaces each element with its factorial. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 64 | Cubes each element in the sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 65 | Calculate the cube root of each element in the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 66 | Round each element in the input sequence to the nearest integer. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 68 | Increment each element until it becomes a multiple of 3 | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 69 | Assign -1, 0, or 1 to each element of the input sequence based on its sign. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 70 | Apply the cosine function to each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 72 | Negate each element in the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 73 | Apply the sine function to each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 75 | Double each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 77 | Apply the tangent function to each element of the sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 79 | Check if each number in a sequence is prime | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 80 | Subtract a constant from each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 83 | Triple each element in the sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 84 | Apply the arctangent function to each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 85 | Square each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 86 | Check if each element is a power of 2. Return 1 if true, otherwise 0. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 87 | Binarize a sequence of integers using a threshold. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 90 | Replaces a specific token with another one. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 91 | Set all values below a threshold to 0 | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 95 | Counts the distinct prime factors of each number in the input list. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 101 | Check if each element is a square of an integer. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 102 | Reflects each element within a range (default is [2, 7]). | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 104 | Apply exponential function to all elements of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 105 | Replaces each number with the next prime after that number. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 106 | Sets all elements to zero except for the element at index 1. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 114 | Apply a logarithm base 10 to each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 121 | Compute arcsine of all elements in the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 122 | Check if each number is divisible by 3. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 123 | Apply arccosine to each element of the input sequence. | lookup | 1 | 1 Map | 2 | 4 | 384 | yes | yes |
| 36 | Classifies each token as 'positive', 'negative', or 'neutral' based on emojis. | lookup | 1 | 1 Map | 2 | 6 | 768 | yes | yes |
| 35 | Alternates capitalization of each character in words. | lookup | 1 | 1 Map | 2 | 9 | 1,872 | yes | yes |
| 37 | Reverses each word in the sequence except for specified exclusions. | lookup | 1 | 1 Map | 2 | 12 | 3,456 | yes | yes |
| 20 | Detect spam messages based on appearance of spam keywords. | lookup | 1 | 1 Map | 2 | 13 | 3,952 | yes | yes |
| 29 | Creates abbreviations for each token in the sequence. | lookup | 1 | 1 Map | 2 | 13 | 3,952 | yes | yes |
| 34 | Calculate the ratio of vowels to consonants in each word. | lookup | 1 | 1 Map | 2 | 16 | 6,144 | yes | yes |
| 26 | Creates a cascading effect by repeating each token in sequence incrementally. | lookup | 1 | 1 Map | 2 | 21 | 10,416 | yes | yes |

### Not Tracr (2)

| Case | Task | Kind | Stages | Primitives in compiled graph | Layers | Width | Parameters (trained) | Trained weights on HF | Compiles with Tracr |
|---|---|---|---|---|---|---|---|---|---|
| ioi_next_token | Indirect Object Identification (IOI) task, trained using next token prediction. | not Tracr | — | — | 6 | 64 | 2,457,600 | no | — |
| ioi | Indirect Object Identification (IOI) task. | not Tracr | — | — | 6 | 64 | 84,934,656 | no | — |

"""InterpBench case inventory, as far as it could be read from this sandbox.

Source: the rendered benchmark_metadata.json on Hugging Face
(cybershiptrooper/InterpBench), read through a web reader on 2026-12-14. This
sandbox cannot download from Hugging Face, so the reader saw about the first
120,000 characters only: 40 entries below, out of 86 models the paper reports.
The Hugging Face folder listing showed at least 50 case folders before
"Load more files".

Each case on Hugging Face ships four files: edges.pkl, ll_model.pth (the
SIIT-trained weights), ll_model_cfg.pkl and meta.json. None ships compiled Tracr
weights; those have to be recompiled from the case's RASP program in the
InterpBench code repository with Tracr.

`family` and `primitives_guess` are inferred from the one-line task description
only. They are placeholders until `inventory_from_source.py` parses the real
RASP programs on a machine that can reach Hugging Face and GitHub.
"""

# case_id: (task, n_layers, d_model, n_heads, d_head, d_mlp, n_ctx, d_vocab_out, family)
CASES = {
    "52": ("Square root of each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "7": ("Count of each token's occurrences", 2, 17, 4, 4, 68, 10, 10, "counting"),
    "13": ("Trend of numeric tokens (increasing/decreasing/constant)", 2, 20, 4, 5, 80, 10, 3, "positional"),
    "63": ("Count of elements less than each element", 2, 24, 4, 6, 96, 10, 10, "counting"),
    "60": ("Increment each element by 1", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "29": ("Abbreviation for each token", 2, 13, 4, 3, 52, 10, 8, "elementwise_map"),
    "79": ("Primality check per element", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "24": ("First occurrence of each token", 2, 36, 4, 9, 144, 10, 3, "positional"),
    "82": ("Halve elements in the second half", 4, 24, 4, 6, 96, 10, 16, "positional"),
    "71": ("Divide each element by sequence length", 2, 24, 4, 6, 96, 10, 60, "numeric_aggregate"),
    "31": ("Anagram check against 'listen'", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "72": ("Negate each element", 2, 4, 4, 1, 16, 10, 20, "elementwise_map"),
    "104": ("Exponential of each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "18": ("Frequency class (rare/common/frequent)", 2, 26, 4, 6, 104, 10, 3, "counting"),
    "110": ("Insert zeros between elements, drop latter half", 2, 20, 4, 5, 80, 10, 11, "positional"),
    "69": ("Sign of each element (-1, 0, 1)", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "87": ("Binarize by threshold", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "80": ("Subtract a constant from each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "83": ("Triple each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "45": ("Double the first half", 3, 24, 4, 6, 96, 10, 16, "positional"),
    "114": ("Base-10 logarithm of each element", 2, 4, 4, 1, 16, 10, 10, "elementwise_map"),
    "33": ("Odd/even token length", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "55": ("Hyperbolic sine of each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "21": ("Extract unique tokens", 4, 50, 4, 12, 200, 10, 3, "positional"),
    "4": ("Fraction of open tokens minus fraction of close tokens", 2, 20, 4, 5, 80, 10, 1, "numeric_aggregate"),
    "30": ("Tag numeric tokens by range", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "90": ("Replace a specific token", 2, 4, 4, 1, 16, 10, 9, "elementwise_map"),
    "39": ("Fraction of 'x' up to each position", 2, 120, 4, 30, 480, 60, 1, "numeric_aggregate"),
    "130": ("Clip elements to [2, 7]", 3, 4, 4, 1, 16, 10, 6, "elementwise_map"),
    "75": ("Double each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "101": ("Perfect-square check", 2, 4, 4, 1, 16, 10, 2, "elementwise_map"),
    "65": ("Cube root of each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "91": ("Set values below a threshold to 0", 2, 4, 4, 1, 16, 10, 9, "elementwise_map"),
    "14": ("Count of 'a' in the input", 2, 8, 4, 2, 32, 10, 10, "counting"),
    "95": ("Count distinct prime factors", 2, 4, 4, 1, 16, 10, 3, "elementwise_map"),
    "84": ("Arctangent of each element", 2, 4, 4, 1, 16, 10, 11, "elementwise_map"),
    "66": ("Round to nearest integer", 2, 4, 4, 1, 16, 10, 6, "elementwise_map"),
    "93": ("Swap element n with n+1 when n is odd", 3, 20, 4, 5, 80, 10, 11, "positional"),
    "ioi": ("Indirect object identification (GPT-2 shaped, not Tracr)", 6, 64, 4, 16, 3072, 16, 50257, "non_tracr"),
    "ioi_next_token": ("IOI trained with next-token loss (not Tracr)", 6, 64, 4, 16, 3072, 16, 50257, "non_tracr"),
}

FIELDS = ("task", "n_layers", "d_model", "n_heads", "d_head", "d_mlp", "n_ctx", "d_vocab_out", "family")


def n_params(n_layers, d_model, n_heads, d_head, d_mlp, d_vocab_in=11, d_vocab_out=11, n_ctx=10):
    attn = 4 * d_model * n_heads * d_head
    mlp = 2 * d_model * d_mlp + d_mlp + d_model
    return n_layers * (attn + mlp) + d_vocab_in * d_model + n_ctx * d_model + d_model * d_vocab_out


def rows():
    for cid, vals in CASES.items():
        r = dict(zip(FIELDS, vals))
        r["case_id"] = cid
        if r["family"] != "non_tracr":
            r["approx_params"] = n_params(r["n_layers"], r["d_model"], r["n_heads"], r["d_head"], r["d_mlp"],
                                          d_vocab_out=r["d_vocab_out"], n_ctx=r["n_ctx"])
        else:
            r["approx_params"] = None
        yield r

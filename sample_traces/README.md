# Sample Traces

This directory can contain sample routing traces for testing and demonstration.

## Creating Sample Traces

To create sample traces without running full collection:

```bash
# Collect a small number of samples
python ../collect/collect_traces.py \
    --model mistralai/Mixtral-8x7B-v0.1 \
    --output_dir ./mixtral \
    --samples 10 \
    --datasets wikitext
```

## Trace Format

Each trace file is a pickle containing a list of dictionaries:

```python
[
    {
        "dataset": "wikitext",           # Source dataset
        "text_sample": "...",            # First 200 chars of input
        "routing_decisions": [           # List of numpy arrays
            # Shape per layer: [sequence_length, top_k]
            array([[0, 3], [1, 2], ...]),  # Layer 0
            array([[2, 5], [0, 1], ...]),  # Layer 1
            ...
        ],
        "num_tokens": 512,               # Sequence length
        "timestamp": 0                   # Collection timestamp
    },
    ...
]
```

## Inspecting Traces

Use the utility script to inspect trace files:

```bash
python ../prophet/utils.py sample_traces.pkl
```

Output:
```
Trace file: sample_traces.pkl
  Number of traces: 10
  Number of MoE layers: 32
  Tokens per trace: min=256, max=512, mean=450.5
  Datasets: ['wikitext']
  Sample routing shape per layer: (512, 2)
```

## Using Traces

```python
from prophet.utils import load_traces, get_trace_stats

traces = load_traces('sample_traces.pkl')
stats = get_trace_stats(traces)
print(f"Loaded {stats['count']} traces with {stats['num_layers']} layers")
```

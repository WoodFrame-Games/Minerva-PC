# The open Drosophila brain: what it weighs, how to run it here

Measured on this box (RTX 5060 8 GB, 32 GB RAM, i5-13400F), 16.12.2026.

## What it is

Not a set of trained weights. The FlyWire release is a **connectome**: the
wiring diagram of one adult female fly brain, 139,255 proofread neurons and
about 50.7M synapses (3,732,460 neuron-pair connections after thresholding).
Running it means simulating those neurons as a spiking network; the published
model is Shiu et al. 2024 (Nature 634:210), leaky integrate-and-fire, one free
parameter: 0.275 mV per synapse.

## Size

| artifact | size | notes |
|---|---:|---|
| `proofread_connections_783.feather` | **813 MB** | pre/post/synapse counts/transmitter probabilities - enough to simulate |
| full FlyWire v783 static release | 10.6 GB | adds `flywire_synapses_783.feather` (9.5 GB of synapse positions) |
| Shiu model repo + v783 data | ~200 MB | code + connectivity parquet, the paper's own model |
| Codex meshes / EM volumes | ~17 GB | 3D shapes, not needed for simulation |

## Download

No login, CC BY 4.0, direct from Zenodo (DOI 10.5281/zenodo.10676866):

```powershell
curl.exe -sL -o proofread_connections_783.feather `
  "https://zenodo.org/records/10676866/files/proofread_connections_783.feather"
```

The Codex portal (`codex.flywire.ai`) needs a Google account and gives other
datasets (BANC, MANC, MAOL, MCNS); the static Zenodo file is the fastest route
for FAFB.

## Run

`tools/fly_lif.py` - a compact numpy re-implementation of the Shiu LIF model
(same constants, inhibition sign from the predicted neurotransmitter):

```powershell
python tools\fly_lif.py --conn C:\Work\gguf\fly\proofread_connections_783.feather `
  --sim-ms 2000 --drive 300
```

Measured:

| | |
|---|---|
| neurons / edges | 138,639 / 16,847,997 |
| inhibitory edges | 7,696,446 (45.7%) |
| simulated 2 s in | **9.13 s wall = 0.22x realtime** |
| spikes | 65,092 (300 driven at 150 Hz) |
| peak RSS | **3.2 GB** |
| commit | 4.1 GB |
| VRAM | 0 |

Single-threaded numpy, model load (813 MB feather) takes under a second.
The published ports are faster: the PyTorch/CUDA re-implementation runs
25-40x faster than Brian2, and a GPU simulator reports 2.4x realtime for the
full CNS on an RTX 3060 12 GB. On this card a CUDA port would be comfortably
faster than the fly lives.

## Does MINERVA help?

No - and that is the honest answer. MINERVA wraps llama.cpp; a spiking network
is a different kind of math (event-driven point neurons, no attention, no
weights to place). Nothing in the planner applies.

What it did contribute is the measurement layer: `tools/watch_pid.py` and
`minerva.sysinfo` produced the RSS/commit/VRAM numbers above on a process that
is not an LLM. The budget planner could schedule a batch of trials under a
memory ceiling, but that is bookkeeping, not inference.

## Limits of the model

No learning, no plasticity, no gap junctions, no neuromodulation, no body;
616 of 139,255 neurons are missing from the Shiu model; Kenyon-cell
connectivity is treated as excitatory, which saturates the mushroom body.
The paper reports 91% of 164 testable predictions matched fly experiments.

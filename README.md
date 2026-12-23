# Landing hazards with an event camera and a spiking network

An event camera reports changes of brightness pixel by pixel and works over a very wide range of light. When does it see landing hazards better than a normal camera? This project simulates both over the same lunar ground, from full sunlight to 0.003 % of it, and trains networks to mark cells with rocks and steep slopes.

![50 ms in slow motion](figures/slow_motion.gif)

50 ms in slow motion at 1 % and at 0.01 % of sunlight. The frame camera is still exposing while the network already answers. Red boxes mark the cells with a hazard.

![Example](figures/example.png)

## Results

![Results](figures/results.png)

![Where the event camera wins, and energy](figures/map_energy.png)

- Down to a thousandth of full sunlight the frame camera is better, by 6 to 24 points of average precision.
- Fast motion alone does not change that. With a fixed 20 ms exposure the frame camera falls behind at 400 px/s, but a shorter exposure brings it back.
- At 0.01 % of sunlight and below the event camera leads at all speeds, by up to 19 points.
- A spiking network needs 1.3 to 4.7 µJ of arithmetic per decision (45 nm estimate), 6 to 23 times less than a convolutional network on the same events. It loses 6 points on average and up to 17 in fast motion.

## How it works

A pixel sends an event when its brightness has changed by a fixed factor. In the dark it becomes slow and misses most of a passing shadow. A spiking neuron adds up its input, leaks, and fires at a threshold:

![One pixel and one neuron](figures/principle.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler is needed for the renderer and the sensor model
cd src
python run.py       # uses the trained networks in results/; about 5 min on two cores
python figures.py
python explain.py   # principle.png
python animate.py   # slow_motion.gif; needs ffmpeg
```

Delete the `.pt` files in `results/` to train again. That takes about two hours on two cores, most of it for the spiking network.

| file | purpose |
|---|---|
| `src/sensor.c` | frame camera and event camera looking at a moving scene |
| `src/data.py` | terrain, hazard maps, samples |
| `src/nets.py` | convolutional and spiking network with the same layers |
| `src/run.py` | training, 28 combinations of light and speed, exposure test, energy |

## Limits

Both cameras are simulated. The spiking network was trained once and ran on a normal processor, so the energy is an estimate from the number of operations, without memory access.

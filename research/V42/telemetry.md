# V42 · GPU measurements

| Cap | Profile | GPU W | Core MHz | Memory MHz | GPU °C | Peak MiB | Power cap active | Thermal slowdown |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 100 W | reference | 97.9 | 932 | 6753 | 53.9 | 7766 | 654/720 | 0/720 |
| 100 W | gate34 | 98.0 | 960 | 6755 | 54.5 | 7770 | 631/702 | 0/702 |
| 150 W | reference | 141.6 | 1599 | 6759 | 59.0 | 7846 | 250/510 | 0/510 |
| 150 W | gate34 | 140.5 | 1582 | 6736 | 59.5 | 7888 | 189/498 | 0/498 |
| 200 W | reference | 160.2 | 1657 | 6747 | 62.5 | 7767 | 3/498 | 3/498 |
| 200 W | gate34 | 162.9 | 1664 | 6760 | 63.3 | 7758 | 2/476 | 2/476 |

Each request contributes equally to the averages. Peak memory is the maximum sampled GPU memory used during a request. Event counts show active samples divided by all in-request samples, including prompt processing. They do not measure exact durations. Thermal slowdown counts software or hardware indications. The GPU power limit is a ceiling. Board power excludes CPU and other system loads.

[Request log](results.csv) · [100 W](gpu-100W.csv) · [150 W](gpu-150W.csv) · [200 W](gpu-200W.csv)

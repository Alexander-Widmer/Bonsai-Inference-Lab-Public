# V43 · GPU measurements

| Cap | Profile | GPU W | Core MHz | Memory MHz | GPU °C | Peak MiB | Power cap active | Thermal slowdown |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 100 W | A | 68.8 | 808 | 5192 | 48.5 | 6874 | 0/574 | 0/574 |
| 100 W | B | 96.6 | 971 | 6731 | 51.9 | 7760 | 214/255 | 0/255 |
| 100 W | C | 96.5 | 1010 | 6728 | 52.0 | 7760 | 204/247 | 0/247 |
| 150 W | A | 68.8 | 806 | 5185 | 48.3 | 6825 | 0/576 | 0/576 |
| 150 W | B | 137.4 | 1572 | 6754 | 55.5 | 7711 | 62/185 | 0/185 |
| 150 W | C | 139.4 | 1603 | 6771 | 55.4 | 7716 | 62/177 | 0/177 |
| 200 W | A | 68.3 | 806 | 5162 | 47.1 | 6996 | 0/581 | 0/581 |
| 200 W | B | 146.6 | 1592 | 6763 | 55.4 | 7741 | 0/183 | 0/183 |
| 200 W | C | 148.6 | 1627 | 6741 | 55.2 | 7737 | 3/175 | 3/175 |

Each request contributes equally to the averages. Peak memory is the maximum sampled GPU memory used during a request. Event counts show active samples divided by all in-request samples, including prompt processing. They do not measure exact durations. Thermal slowdown counts software or hardware indications. The GPU power limit is a ceiling. Board power excludes CPU and other system loads.

[Request log](results.csv) · [100 W](gpu-100W.csv) · [150 W](gpu-150W.csv) · [200 W](gpu-200W.csv)

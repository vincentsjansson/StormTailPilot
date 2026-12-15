# StormTailPilot

A pilot study in extreme value analysis of Swedish windstorm gusts. I built it to check that I can do the statistics behind a proposed bachelor's thesis on windstorm tail risk in forestry, where clearcut and continuous cover management are compared from hazard to reinsurance layer.

The pilot goes from raw SMHI station data to return levels with uncertainty, and ends with a stylised example of how a difference in vulnerability grows in a high excess-of-loss layer.

## Results in brief

| Station | Storms per winter | Shape ξ | p, test of ξ = 0 | 100-year gust, fitted ξ (m/s) | 100-year gust, ξ = 0 (m/s) |
| --- | --- | --- | --- | --- | --- |
| Hanö A, coast | 7.1 | −0.07 | 0.36 | 47.6 [44.1, 51.6] | 51.3 [47.6, 54.3] |
| Harstena A, coast | 7.3 | −0.15 | 0.04 | 33.4 [30.2, 36.2] | 38.4 [35.7, 41.0] |
| Malexander A, inland | 7.9 | −0.04 | 0.56 | 32.5 [29.0, 37.2] | 34.1 [31.9, 36.3] |
| Kettstaka A, inland | 9.3 | −0.04 | 0.42 | 30.5 [26.0, 35.0] | 32.2 [30.1, 34.1] |

Hourly maximum gusts at station height, October to March. Brackets are 95 % intervals from a bootstrap over whole winters.

![Return levels per station](figures/summary_return_levels.png)

The shape parameter is slightly negative at all four stations, but only Harstena can be told apart from an exponential tail (ξ = 0), and only just. Threshold and declustering choices move the 100-year gust by at most 1.5 m/s. The assumption about an upper bound on the wind tail moves it by 1.6 to 5.0 m/s, and the sampling uncertainty is about 3 to 5 m/s either way.

![Layer amplification](figures/summary_layer_amplification.png)

If every storm loss is 20 % higher, the expected loss in a layer attaching at the 10-year loss rises by roughly 40 %, and at the 100-year loss by 60 % or more. For a Pareto tail with index α the factor would be exactly c^α at any height. Here the loss tail is not Pareto, so the amplification grows with the height of the layer. The damage function is a stylised cubic one from the building-loss literature (Klawa and Ulbrich, 2003), so the mechanism is the point, not the numbers.

## Notebooks

The notebooks explain the theory and the reasoning behind each step in Swedish. Run them in order from the `notebooks/` folder. Each one reads the raw files itself, so once `01_data` has downloaded the data, any notebook can be run on its own.

| Notebook | What it does | Main output |
| --- | --- | --- |
| `00_setup_check` | Checks the environment and that the `stormtail` package imports | |
| `01_data` | Downloads SMHI gust data (parameter 21, corrected archive) and checks coverage and quality flags | Choice of four stations |
| `02_eda` | Monthly and annual maxima, seasonality, trend tests | October to March, stationary model |
| `03_declustering` | Runs declustering and the choice of run length | Run length 24 h |
| `04_threshold` | Mean residual life and parameter stability plots | Threshold at the 99th percentile |
| `05_gpd_fit` | Maximum likelihood fit of the GPD, coded from scratch and compared with scipy, likelihood surfaces, QQ plots | Shape and scale per station |
| `06_return_levels` | Return levels, likelihood ratio test of ξ = 0, season bootstrap | `results/fas6_returnivaer.csv` |
| `07_sensitivity` | Threshold, run length and one suspicious value | `results/fas7_kanslighet.csv` |
| `08_layer_example` | Why c becomes c^α in a layer, analytically and by Monte Carlo | `results/fas8_lagerforstarkning.csv` |
| `09_summary_figures` | The two figures above, with English labels | `figures/summary_*.png` |

## Code

Functions used in more than one notebook live in the package `src/stormtail/`. Each notebook adds `src/` to the Python path in its first cell.

| Module | Contents |
| --- | --- |
| `data.py` | Station list, download and reading of the SMHI files, October to March filter, observed seasons |
| `declustering.py` | Runs declustering, and the storm peaks with their seasons that the return levels need |
| `gpd.py` | GPD negative log-likelihood, maximum likelihood fit, quantiles, return levels and the season bootstrap |
| `layers.py` | Hazard model per station, stylised damage function, expected layer loss and amplification, local Pareto slope |

The tests in `tests/` check the declustering on a small series that can be worked out by hand, the likelihood against scipy, that the fit recovers known parameters from simulated data, that quantiles and return levels are continuous at ξ = 0, that the layer ratio is exactly c^α for a Pareto tail, and that the bootstrap is reproducible with a fixed seed.

## Key modelling choices

| Choice | Reason |
| --- | --- |
| October to March only | Winter storms and summer convective gusts are different mechanisms, and mixing them in one GPD gives parameters that describe neither. |
| Stationary model | Linear trends in annual maxima were negative at all four stations but none significant (p = 0.15 to 0.66). Trends larger than about 1 to 2 m/s per decade can be ruled out, smaller ones cannot. |
| Runs declustering with a 24-hour gap | It sits after the knee in the extremal index curve and before separate storms start to merge at 48 hours. Longer gaps cut the storm rate by up to about 30 % but barely change the return levels, because merged events keep the highest peak. |
| Threshold at the 99th percentile per station | Mean residual life and stability plots agree for three stations. Malexander sits at the edge of the stable region, and moving its threshold to 17 m/s changed its 100-year gust by 0.4 m/s. |
| Number of winters from observed hours | The storm rate is divided by the observed October to March hours, not by calendar years, so data gaps do not understate the rate. |
| Both ξ̂ and ξ = 0 reported | A likelihood ratio test cannot separate them at three of four stations, and assuming an upper bound that the data barely supports would understate the longest return periods. |
| Bootstrap over whole winters | It keeps the year-to-year variation in storm counts and keeps storms from the same stormy winter together. |
| Extremes kept, not removed | A 32.1 m/s value at Kettstaka (December 2015) is flagged but kept, since removing extremes without evidence of a measurement error censors the tail. Without it, the fitted ξ at Kettstaka moves from −0.04 to −0.10. |

## Limitations

Four point stations, not an area or a portfolio, and no spatial dependence between them. About 30 winters, so anything beyond roughly 30 years is extrapolation. The damage function is for buildings, has no cap, and the vulnerability factor c is assumed rather than estimated. Calibrating c for forest stands, and how it changes with wind speed, is what the thesis would do.

## How to run

```bash
conda env create -f environment.yml
conda activate stormtail
pytest          # runs the tests in tests/
jupyter lab
```

Run `00_setup_check.ipynb` to check the environment, then `01_data.ipynb` once to download the station files into `data/raw/`, which is not tracked by git. The download only fetches files that are not already there.

Data: SMHI Open Data, meteorological observations API (`https://opendata-download-metobs.smhi.se/api/version/1.0`), parameter 21 (gust wind, hourly maximum), corrected archive.

Built with an AI assistant (Claude) as tutor and coding aid. The modelling choices and their reasons are listed above.

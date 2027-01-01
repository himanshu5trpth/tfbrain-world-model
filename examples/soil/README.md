# Soil temperature example

Real data to try TFBrain on. It needs no download, no account and no GPU.

```
python examples/soil/try_it.py
```

**Task.** The sun is the input. TFBrain reads the soil temperature at 5 and 10 cm depth from other sensors, finds a rule for the next hour and forecasts 24 hours for a given sunshine. It learns from days 1 to 21 of every month and is tested on the days after that. Only 300 hours carry labels.

**What we got** (seed 0, about 3 minutes on a CPU, small differences between computers are normal):

```
change of soil_5  = -0.05904*soil_5 +5.348*sun -0.001169*soil_5*soil_5 +4.496e-05*soil_10*soil_10*soil_10
change of soil_10 = +0.08191*soil_5 -0.09711*soil_10 +1.526*sun
```

How to read the second line: the soil at 10 cm warms when the layer above it is warmer, cools when it is warm itself, and gains heat from the sun.

| Typical error over 24 hours | 5 cm | 10 cm |
|---|---|---|
| TFBrain | 2.84 °C | 1.83 °C |
| Nothing changes | 7.80 °C | 3.78 °C |
| Same hour of the day before | 2.40 °C | 1.62 °C |

Desert days are much alike, so "same hour of the day before" is hard to beat, and it uses measured temperatures at both depths, which TFBrain does not get for the test days. This example shows how to use the code. It is not a result of the paper.

## Columns of `soil.csv`

One row per hour, 8,784 rows, local standard time. Empty cells are missing readings.

| Column | Meaning |
|---|---|
| `air`, `surface` | Air temperature and infrared surface temperature, °C, hourly average |
| `humidity` | Relative humidity, % |
| `moisture_5` | Soil water content at 5 cm, m³/m³ |
| `soil_5`, `soil_10`, `soil_20`, `soil_50` | Soil temperature at that depth in cm, °C |
| `sun` | Solar radiation, W/m², average over the hour that ends at `time` |

## Source

U.S. Climate Reference Network, station Mercury 3 SSW, Nevada, 2024, version 2 hourly data of the NOAA National Centers for Environmental Information, file [CRNH0203-2024-NV_Mercury_3_SSW.txt](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/2024/CRNH0203-2024-NV_Mercury_3_SSW.txt). It is a work of the U.S. government and in the public domain. NOAA does not endorse this project and gives no warranty for the data. We kept ten columns, renamed them and left missing readings empty.

If you write about these data, NOAA asks for a reference to Diamond et al. (2013), U.S. Climate Reference Network after one decade of operations, *Bulletin of the American Meteorological Society* 94, 485–498, [doi 10.1175/BAMS-D-12-00170.1](https://doi.org/10.1175/BAMS-D-12-00170.1). For the soil data: Bell et al. (2013), *Journal of Hydrometeorology* 14, 977–988, [doi 10.1175/JHM-D-12-0146.1](https://doi.org/10.1175/JHM-D-12-0146.1).

# Evidence for a close companion to TYC 5801-143-1

ESA’s Gaia space telescope scanned TYC 5801-143-1 dozens of times between 2014 and 2019. At some angles the star’s image looked almost symmetrical. At others, extra light appeared on one side. This pattern points to **a fainter companion just southwest of the star**.

Gaia’s [Astrometric Field](https://gea.esac.esa.int/archive/documentation/GDR4/Introduction/chap_cu0int/cu0int_sec_mission/cu0int_ssec_spacecraft_intro.html) (AF) has nine strips of detectors. We used the last eight (AF2–9) to estimate the companion’s position and brightness. From those estimates, we could predict which side of the image would show extra light on the first strip (AF1).

When we repeated the analysis using AF1 alone, we got almost the same answer. The companion would be about a tenth of an arcsecond away and **18% as bright as the main star**.

| Detectors | Visits | Separation | Angle east of north | Flux ratio |
| --- | ---: | ---: | ---: | ---: |
| AF2–9 | 44 | 103.5 mas | 231.6° | 0.179 |
| AF1 | 33 | 102.9 mas | 232.1° | 0.181 |

The two groups shared Gaia’s optics and 32 visits. When we count scans in opposite directions together, both groups have a gap from about 25° to 115°. We’d expect the image to look most uneven near 51°, right in that gap.

## Independent verification

We still need another telescope to confirm the companion. I’ll ask astronomers to review the analysis and use speckle imaging to look for a second point of light beside the star (Gaia DR4 `6839225004966740992`).

The model puts it **0.10″ away at a position angle of 232°**, about two magnitudes fainter than the main star. It may have moved since 2019.

If you can observe the star, have earlier images of it or spot a problem with the analysis, please [email me](mailto:taneja.vimanyu@gmail.com?subject=TYC%205801-143-1).

## Run the analysis

We tested the analysis with Python 3.12. Once you’ve installed the packages, you can run it offline using the [included data](data/).

```sh
python -m pip install -r requirements.txt
python verify.py
```

To plot the AF1 measurements against the prediction, run `python verify.py --plot`.

To check the measurements against [Gaia’s images](https://gaia.aip.de/metadata/gaiadr4/epoch_image/), run `python rebuild.py --sources`. Download the four files it lists (1.4 GB total) into one folder. Then run `python rebuild.py /path/to/files`.

## Acknowledgements

**GPT-6.3 Astra** in OpenAI Codex played a key role in identifying this candidate companion.

[DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium) processed the [ESA Gaia](https://www.cosmos.esa.int/gaia) data with funding from national institutions participating in the Gaia Multilateral Agreement.

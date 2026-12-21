# Roadmap

What groundtruth aims to do next, in order, planned for 2027. The first phase finds ships in
free Copernicus images, with ships' own position reports as labels; the second brings the
detectors to where the data is and makes results easier to verify and publish. Better plane
detection in PlanetScope scenes is on hold until there is imagery to train and test on.

## Phase 1: ships in Copernicus images

- **Ships in Sentinel-1 radar images.** Radar sees ships at night and through clouds, and
  Sentinel-1 data is free worldwide. Comparing detections with ships' public position
  reports (AIS) shows ships that don't report their position: a key question for research
  on illegal fishing, sanctions evasion and maritime safety. Measured on the public
  [xView3](https://iuu.xview.us/) dataset, against a classical CFAR detector as the
  baseline to beat (`scripts/xview3.py`), and compared with AIS in Danish waters
  (`scripts/sentinel1_ais.py`): on ten scenes, the baseline found 234 of 267 ships
  reporting by AIS on the open sea, correcting for the shift of moving ships along the
  satellite's track. A network trained on AIS reports alone, with no hand labels
  (`scripts/sentinel1_detector.py`), found 249 of them with fewer unmatched detections,
  and estimated ship lengths with a median error of 12%, against 16% for the baseline.
  A look at its 309 unmatched detections found 3 likely ships without AIS; most were fixed
  objects or second detections of large ships. Still to do: labels at the middle of a
  ship's echo rather than its brightest pixel, which should keep large ships from being
  marked twice; a map of fixed objects from more days; several training runs to show how
  much the result varies; and the network in the command-line tool.
- **Ships in Sentinel-2 images,** free worldwide at 10 m every few days. The same position
  reports can label them, with no hand labels, after correcting for the ships' movement
  between a report and the image. Optical images show ships only by day and through clear
  sky, and at 10 m small ships cover a few pixels, so results will be reported by ship
  length. Training and test scenes come from different days, with cloudy scenes left out.

Success criteria: the Sentinel-1 detector's recall and precision on xView3 published, and
its spread over several training runs; the Sentinel-2 detector measured the same way as the
Sentinel-1 one, on days never used in training, against a simple brightness baseline.

## Phase 2: running near the data, and verifiable results

- **Running in the Copernicus Data Space Ecosystem,** for example as an openEO process, so
  that researchers can scan an area and time range without downloading imagery.
- **Verifiable reports.** Each scan records the scene's identifier and checksum, the model
  version and its settings, and exports detections as GeoJSON, so that journalists and
  human rights investigators can check findings before they publish them. This follows the
  [Berkeley Protocol on Digital Open Source Investigations](https://www.ohchr.org/en/publications/policy-and-methodological-publications/berkeley-protocol-digital-open-source).
  In the command-line tool, `scan` records this provenance and `verify` repeats a scan
  from its report; the Sentinel-1 comparison records the product and its checksum.

Success criteria: a working, documented openEO process or notebook, and verifiable reports
for Sentinel scans in the command-line tool.

Optional goals, as time allows, each with its own evaluation published:

- **Activity over time:** counts of planes at an airport, or ships in a port, across many
  dates, flagging unusual changes, for research on economic activity and disaster response.
- **Small models on low-power hardware:** speed and accuracy of the compact models, as a
  step toward running them on board satellites.

## Schedule

| Weeks | Work | Milestone |
| ----- | ---- | --------- |
| 1–6 | Sentinel-1 detector: measured on xView3, in the command-line tool | Sentinel-1 release |
| 7–18 | Sentinel-2 ship detector: scenes, labels from position reports, training, test | Sentinel-2 results |
| 19–22 | Sentinel-2 detector and verifiable reports for Sentinel scans in the command-line tool | Phase 1 release |
| 23–30 | openEO or Copernicus Data Space Ecosystem integration | Integration |
| 31–34 | Optional goals as time allows; final report and release | Phase 2 release |

## On hold: planes in PlanetScope scenes

The plane detector finds 95% of the planes in RarePlanes airport scenes shrunk to 3 m, but
only 29 of the 42 planes labeled in real PlanetScope scenes: PlanetScope renders planes
hazier and softer, and white planes on bright concrete are the ones it misses. No public
PlanetScope dataset labels every plane in whole airport scenes, so the detector can't learn
PlanetScope's look properly, and the test covers only two scenes from one region (see
[whole airport scenes](../README.md#whole-airport-scenes)). This work resumes if imagery
becomes available under terms that allow publishing the results.

**Data.** Two visual (RGB) orthorectified scenes, from different seasons, of each of 30 civil
airports, none in a conflict area, clipped to 5 × 5 km: about 1,500 km² in all. With less
imagery, one scene per training airport, or fewer airports.

- Europe: Frankfurt, Amsterdam Schiphol, London Heathrow, Paris Charles de Gaulle, Madrid
  Barajas, Helsinki
- North America: Atlanta, Chicago O'Hare, Los Angeles, Dallas/Fort Worth, Denver, Phoenix,
  Anchorage, Toronto Pearson, Mexico City
- South America: São Paulo Guarulhos, Bogotá, Santiago de Chile
- Africa: Johannesburg, Nairobi, Casablanca
- Middle East: Dubai, Doha
- Asia: Singapore Changi, Tokyo Haneda, Seoul Incheon, Bangkok Suvarnabhumi, Delhi
- Oceania: Sydney, Auckland

**Labels.** `scripts/planet_import.py` clips the scenes and labels the training ones with the
two models; each is then corrected by hand in `scripts/label_scenes.py`. Test scenes are
labeled entirely by hand, so the test doesn't inherit the models' own mistakes.

**Split.** 22 airports for training and 8 as test sites never seen in training: Madrid,
Helsinki, Denver, Bogotá, Nairobi, Doha, Seoul Incheon and Auckland. Epochs and the
threshold are chosen on held-back scenes of training airports, never on test airports.

**Success criteria**, measured once on the 8 test airports after the model is frozen:

- recall of at least 0.85 at a precision of at least 0.85 for planes at least 20 m long
  (now 29 of 42, a recall of 0.69);
- average precision on the RarePlanes test scenes at most 0.02 below the current 0.98;
- results per airport and per plane size published, failures included.

## Also open

- Labeled examples of ships moored along quays, to find the ships the model misses there.

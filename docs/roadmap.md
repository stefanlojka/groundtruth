# Roadmap

What groundtruth aims to do next, in order, planned for March 2027 to February 2028. The
first phase makes the plane detector reliable on PlanetScope imagery; the second carries
the approach over to free Copernicus data and makes results easier to verify and publish.

## Phase 1: planes in PlanetScope scenes

The plane detector finds 95% of the planes in RarePlanes airport scenes shrunk to 3 m, but
only 29 of the 42 planes labeled in real PlanetScope scenes: PlanetScope renders planes
hazier and softer, and white planes on bright concrete are the ones it misses. No public
PlanetScope dataset labels every plane in whole airport scenes, so the detector can't learn
PlanetScope's look properly, and the test covers only two scenes from one region (see
[whole airport scenes](../README.md#whole-airport-scenes)).

**Data.** Two PlanetScope scenes from different seasons of each of 30 civil airports on six
continents, none in a conflict area, clipped to 5 × 5 km around the airport. Visual
(RGB) orthorectified scenes, preferably from SuperDove satellites:

- Europe: Frankfurt, Amsterdam Schiphol, London Heathrow, Paris Charles de Gaulle, Madrid
  Barajas, Helsinki
- North America: Atlanta, Chicago O'Hare, Los Angeles, Dallas/Fort Worth, Denver, Phoenix,
  Anchorage, Toronto Pearson, Mexico City
- South America: São Paulo Guarulhos, Bogotá, Santiago de Chile
- Africa: Johannesburg, Nairobi, Casablanca
- Middle East: Dubai, Doha
- Asia: Singapore Changi, Tokyo Haneda, Seoul Incheon, Bangkok Suvarnabhumi, Delhi
- Oceania: Sydney, Auckland

They vary the surface (concrete, asphalt), the climate (snow at Anchorage and Helsinki,
desert at Phoenix, Dubai and Doha), the sun angle and the mix of airliners and cargo jets.
Two dates per airport add seasonal change and a different set of parked planes. Archive
scenes from 2022 to 2026 suffice; no new acquisitions are needed. Clipped, the 60 scenes
cover about 1,500 km²; the budget is at most 6,000 km², to be used within a year of the
imagery becoming available. If whole scenes have to count, the plan shrinks to 20
airports, or to one scene per training airport and two per test airport.

The imagery is for non-commercial research only and may not be shared, so it stays in the
untracked `data/` folder, like the other datasets. Before models or labels made from it
are published, its license terms have to allow that; if they don't, only the code and the
results are published.

**Labels.** `scripts/planet_import.py` clips each scene to its airport and labels the
training scenes with the two models (`scripts/planet_labels.py`): a plane is where one model
is sure and the other half sure. Every training scene is then checked and corrected by
hand in `scripts/label_scenes.py`. Test scenes are labeled entirely by hand, so the test
doesn't inherit the models' own mistakes.

**Split.** 22 airports for training and 8, on different continents, as test sites never
seen in training: Madrid, Helsinki, Denver, Bogotá, Nairobi, Doha, Seoul Incheon and
Auckland. Epochs and the threshold are chosen on held-back scenes of training
airports, never on test airports.

**Training.** The detector learns from the training airports together with the RarePlanes
and PlanesNet data it uses now, with augmentation across PlanetScope's range of pixel
sizes (3.0 to 4.2 m across satellite generations), haze and tone.

**Success criteria**, measured once on the 8 test airports after the model is frozen:

- recall of at least 0.85 at a precision of at least 0.85 for planes at least 20 m long
  (now 29 of 42, a recall of 0.69);
- average precision on the RarePlanes test scenes at most 0.02 below the current 0.98;
- results per airport and per plane size published, failures included.

Then the detector goes into the command-line tool and the web demo.

## Phase 2: Copernicus data and verifiable results

Core goals:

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
- **Running in the Copernicus Data Space Ecosystem,** for example as an openEO process, so
  that researchers can scan an area and time range without downloading imagery.
- **Verifiable reports.** Each scan records the scene's identifier and checksum, the model
  version and its settings, and exports detections as GeoJSON, so that journalists and
  human rights investigators can check findings before they publish them. This follows the
  [Berkeley Protocol on Digital Open Source Investigations](https://www.ohchr.org/en/publications/policy-and-methodological-publications/berkeley-protocol-digital-open-source).
  In the command-line tool, `scan` records this provenance and `verify` repeats a scan
  from its report; the Sentinel-1 comparison records the product and its checksum.

Optional goals, as time allows:

- **Ships in Sentinel-2 images,** at 10 m every few days, building on the PlanetScope ship
  model.
- **Activity over time:** counts of planes at an airport, or ships in a port, across many
  dates, flagging unusual changes, for research on economic activity and disaster response.
- **Small models on low-power hardware:** speed and accuracy of the compact models, as a
  step toward running them on board satellites.

Success criteria: the Sentinel-1 ship detector's recall and precision on xView3
published; a working, documented openEO process or notebook; verifiable reports in the
command-line tool; and, for any optional goal taken up, its own evaluation published.

## Schedule

| Weeks | Work | Milestone |
| ----- | ---- | --------- |
| 1–4 | Choose, clip and check the PlanetScope scenes | All scenes in hand |
| 5–10 | Automatic labels, hand review of training scenes, hand labels of test scenes; fix the split | Labeled dataset |
| 11–18 | Training and model selection on training airports only | Model frozen |
| 19–20 | One evaluation on the 8 test airports | Phase 1 results |
| 21–24 | Detector in the command-line tool and the demo; results published | Phase 1 release |
| 25–34 | Sentinel-1 ship detection, measured on xView3, compared with AIS | Sentinel-1 detector |
| 35–40 | Verifiable reports | Reports in the command-line tool |
| 41–48 | openEO or Copernicus Data Space Ecosystem integration; optional goals as time allows | Integration |
| 49–52 | Final report and release | Phase 2 release |

## Also open

- Labeled examples of ships moored along quays, to find the ships the model misses there.
